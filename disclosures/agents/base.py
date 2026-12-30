"""What every specialist shares: sources, findings, the tool loop and the citation check.

A specialist is a model with tools over one data source. It answers a question with a
`Finding`: a short text in which every claim is followed by source ids such as [P2].

Two rules are enforced in code, not left to the prompt:

* Point in time. The `as_of` date is applied by the server inside every tool call. The
  model cannot widen it, so it never sees anything published after that date.
* Grounded or refuse. Everything a tool shows the model is registered as a numbered source.
  A text that cites no registered source is replaced by a refusal.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

MAX_STEPS = 5  # rounds of tool calls before a specialist has to answer
NO_ANSWER = "NO_ANSWER"
REFUSAL = "I could not find support for an answer in the sources."
REFUSAL_SV = "Jag hittade inget stöd för ett svar i källorna."
SWEDISH = frozenset(
    [
        "och",
        "att",
        "det",
        "som",
        "är",
        "för",
        "med",
        "inte",
        "har",
        "den",
        "av",
        "på",
        "till",
        "vid",
        "eller",
        "hur",
        "vad",
        "vem",
        "när",
        "var",
        "många",
        "mycket",
        "inga",
        "enligt",
        "under",
        "efter",
        "från",
        "finns",
        "ingen",
        "några",
        "aktier",
        "köpte",
        "sålde",
        "vilket",
        "vilken",
        "vilka",
        "ett",
        "om",
    ]
)
ENGLISH = frozenset(
    [
        "the",
        "and",
        "of",
        "to",
        "is",
        "was",
        "for",
        "that",
        "not",
        "has",
        "have",
        "with",
        "what",
        "how",
        "who",
        "when",
        "did",
        "does",
        "were",
        "which",
        "many",
        "much",
        "during",
        "after",
        "from",
        "are",
        "there",
        "been",
        "any",
        "this",
        "shares",
        "bought",
        "sold",
    ]
)


def language(text: str) -> str | None:
    """ "sv" or "en" by the common words of each, None when the text is too short to tell."""
    # Each word once: an English title in a Swedish question repeats "the" and "of".
    words = set(re.findall(r"[A-Za-zÅÄÖåäö]+", text))
    lower = {w.lower() for w in words}
    # å, ä and ö mark a Swedish word, but not in a capitalised one, which is often a name
    # (Åberg, Industrivärden) and stands the same in an English sentence.
    marked = {w for w in words if w.islower() and set(w) & set("åäö")}
    sv = len((lower & SWEDISH) | marked)
    en = len(lower & ENGLISH)
    if sv + en < 2 or sv == en:
        return None
    return "sv" if sv > en else "en"


def in_language(text: str, *asked: str) -> str:
    """The fixed refusal in Swedish when the user wrote Swedish. Any other text as it is.

    The models answer in the language of the question. The refusal is not written by a
    model, so it is matched here. `asked` is the user's message and then the question it
    was rewritten to, which settles it when the message is too short to tell.
    """
    if text != REFUSAL:
        return text
    return REFUSAL_SV if spoken(*asked) == "sv" else REFUSAL


def spoken(*asked: str) -> str | None:
    """The language of the first of `asked` that is long enough to tell, "sv" or "en"."""
    return next((found for a in asked if (found := language(a))), None)


def reply_rule(tongue: str | None) -> str:
    """One more rule for a system prompt: the language to reply in, named outright.

    "In the language of the question" is not enough for a small model: it replies in
    Swedish to an English question about Swedish documents, and says what is missing in
    English. Nothing is added when the language could not be told.
    """
    name = {"sv": "Swedish", "en": "English"}.get(tongue or "")
    if not name:
        return ""
    return (
        f"\n- The user writes in {name}. Write your whole reply in {name}, also when you say "
        "what is missing."
    )


CITATION = re.compile(r"\[([A-Z]\d+(?:\s*,\s*[A-Z]\d+)*)\]")  # [P1] or [P1, R3]


@dataclass(frozen=True)
class Source:
    """One thing a specialist showed the model: a passage, or the result of a query."""

    id: str  # the specialist's letter and a running number, e.g. "P2"
    kind: str  # name of the specialist it came from
    title: str
    text: str
    url: str
    company: str = ""
    published: str = ""  # ISO 8601, UTC, or empty when the source is not a dated document
    release_id: int | None = None
    page: int | None = None


class Sources:
    """The sources one specialist has shown its model during one question."""

    def __init__(self, kind: str, prefix: str) -> None:
        self.kind = kind
        self.prefix = prefix
        self.by_key: dict[str, Source] = {}

    def add(self, key: str, **fields) -> Source:
        """Register a source, or return the one already registered under `key`."""
        if key not in self.by_key:
            source_id = f"{self.prefix}{len(self.by_key) + 1}"
            self.by_key[key] = Source(id=source_id, kind=self.kind, **fields)
        return self.by_key[key]

    def all(self) -> list[Source]:
        return list(self.by_key.values())


class SourcePool:
    """Several registers side by side, one per data source, for an agent that reads them all.

    Each register numbers its own sources, so ids stay unique across the pool ([P1], [I1]).
    """

    def __init__(self, registers: list[Sources]) -> None:
        self.registers = {r.kind: r for r in registers}

    def __getitem__(self, kind: str) -> Sources:
        return self.registers[kind]

    def all(self) -> list[Source]:
        return [s for r in self.registers.values() for s in r.all()]


@dataclass
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0

    def count(self, message: AIMessage) -> None:
        usage = message.usage_metadata or {}
        self.tokens_in += usage.get("input_tokens", 0)
        self.tokens_out += usage.get("output_tokens", 0)


@dataclass
class Finding:
    """A specialist's answer to the question it was given."""

    specialist: str
    question: str
    text: str
    answerable: bool
    sources: list[Source] = field(default_factory=list)  # the sources the text cites
    tool_calls: list[dict] = field(default_factory=list)  # {"name", "args", "result"}
    usage: Usage = field(default_factory=Usage)
    stopped_early: bool = False  # ran out of steps while still calling tools
    rounds: int = 0  # replies in which the model called tools
    seen: int = 0  # sources the tools showed the model, cited or not
    latency_ms: int = 0
    round: int = 1  # 2 when the task was a follow-up from the supervisor's review


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """A tool definition in the function-calling format every chat model integration accepts."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def today(as_of: str | None) -> str:
    """The date a question is answered on: `as_of` if given, otherwise the current date."""
    return (as_of or datetime.now(UTC).strftime("%Y-%m-%d"))[:10]


def day_end(day: str | None) -> str | None:
    """'2026-11-05' -> '2026-11-05T23:59:59Z'. Full timestamps and None pass through."""
    if not day:
        return None
    return day + "T23:59:59Z" if len(day) == 10 else day


STRAY = re.compile(rf"[ \t]*\w*{NO_ANSWER}[:.]?[ \t]*(\n?)")


def unmarked(text: str) -> str:
    """The text without a NO_ANSWER that the model wrote in the middle of an answer.

    A model can say what it did not find, write the marker and go on with what it did find.
    That is an answer with sources, and the marker is not for the reader.
    """

    def gap(match: re.Match) -> str:
        if match.start() == 0 or text[match.start() - 1] == "\n":
            return ""
        return "\n" if match.group(1) else " "

    return STRAY.sub(gap, text).strip()


def check_citations(text: str, sources: list[Source]) -> tuple[str, bool, list[Source]]:
    """Apply the grounded-or-refuse rule. Returns the text, whether it answers, and what it cites.

    A text starting with NO_ANSWER is the model's own refusal. The rest of it says what is
    missing and is passed on, without source ids. Any other text must cite at least one of
    `sources`, and a marker further into it is taken out.
    """
    text = text.strip()
    if not text or text.startswith(NO_ANSWER):
        reason = re.sub(rf"\s*{CITATION.pattern}", "", text.removeprefix(NO_ANSWER)).strip(" :\n")
        return reason or REFUSAL, False, []
    by_id = {s.id: s for s in sources}
    cited = dict.fromkeys(
        i for group in CITATION.findall(text) for i in re.split(r"\s*,\s*", group)
    )
    valid = [by_id[i] for i in cited if i in by_id]
    if not valid:
        return REFUSAL, False, []
    return unmarked(text), True, valid


# What a tool result lists, by the key it lists it under: singular and plural.
LISTED = {
    "passages": ("passage", "passages"),
    "rows": ("row", "rows"),
    "entities": ("match", "matches"),
    "events": ("event", "events"),
    "steps": ("step", "steps"),
}


def outcome(result: dict, new: list[str]) -> str:
    """What one tool call returned, in a few words, such as "8 passages, 4 new → P9–P12".

    `new` holds the ids of the sources the call registered. The web client shows this text
    under each tool call in its picture of how an answer was made.
    """
    if "error" in result:
        return f"error: {result['error']}"[:200]
    if "companies" in result and "entity" not in result:
        n = len(result["companies"])
        return f"{n} {'company' if n == 1 else 'companies'}"
    key = next((k for k in LISTED if k in result), "")
    if key:
        items = result[key]
        text = f"{len(items)} {LISTED[key][len(items) != 1]}"
    elif "entity" in result:  # the relations of one node of the knowledge graph
        items = [result["entity"]]
        text = f"relations of {result['entity']['name']}"
    else:
        return ""
    if key == "passages" and 0 < len(new) < len(items):
        text += f", {len(new)} new"
    if new:
        text += f" → {new[0] if len(new) == 1 else f'{new[0]}–{new[-1]}'}"
    elif items:
        text += ", all seen before"
    return text


class Specialist:
    """A model with tools over one data source. Subclasses supply the prompt and the tools."""

    name: str  # how the supervisor refers to it, e.g. "press"
    prefix: str  # letter of its source ids, e.g. "P"
    summary: str  # one sentence for the supervisor: what this specialist can answer
    tools: list[dict]
    max_steps = MAX_STEPS

    def __init__(self, model: BaseChatModel) -> None:
        self.model = model.bind_tools(self.tools)

    def system_prompt(self, today: str) -> str:
        raise NotImplementedError

    def sources(self) -> Sources | SourcePool:
        """An empty register for one question."""
        return Sources(self.name, self.prefix)

    def call(self, name: str, args: dict, as_of: str | None, sources) -> dict:
        """Run one tool call. Whatever it returns to the model must be registered in `sources`."""
        raise NotImplementedError

    def run(self, question: str, as_of: str | None = None, tongue: str | None = None) -> Finding:
        """Answer `question`. `tongue` is the user's language, when it is known."""
        started = time.monotonic()
        sources = self.sources()
        finding = Finding(self.name, question, text="", answerable=False)
        system = self.system_prompt(today(as_of)) + reply_rule(tongue or language(question))
        messages = [SystemMessage(system), HumanMessage(question)]

        reply = self.model.invoke(messages)
        for _ in range(self.max_steps):
            finding.usage.count(reply)
            if not reply.tool_calls:
                break
            finding.rounds += 1
            messages.append(reply)
            for call in reply.tool_calls:
                before = {s.id for s in sources.all()}
                result = self.call(call["name"], call["args"], as_of, sources)
                new = [s.id for s in sources.all() if s.id not in before]
                content = json.dumps(result, ensure_ascii=False)
                messages.append(ToolMessage(content, tool_call_id=call["id"]))
                finding.tool_calls.append(
                    {"name": call["name"], "args": call["args"], "result": outcome(result, new)}
                )
            reply = self.model.invoke(messages)
        else:
            finding.usage.count(reply)
            finding.stopped_early = bool(reply.tool_calls)

        finding.text, finding.answerable, finding.sources = check_citations(
            str(reply.text), sources.all()
        )
        finding.seen = len(sources.all())
        finding.latency_ms = int((time.monotonic() - started) * 1000)
        return finding
