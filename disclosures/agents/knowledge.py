"""The specialist that answers from the knowledge graph: how companies, people and
announcements are related.

The other specialists each read one source. This one reads the links between them, built
by `disclosures/graph.py`: that a company is written differently in each source, who holds
which position where, and which dated events a company has announced. It runs fixed
queries with the model's arguments (see `disclosures/cloud/graph.py`), and each result
becomes a source it can cite.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from langchain_core.language_models import BaseChatModel

from ..cloud.graph import MAX_HOPS, NAMED, NO_CUTOFF, GraphStore, Link
from ..graph import EVENT_TYPES, FORMS, Node, company_name, plain
from .base import NO_ANSWER, Sources, Specialist, day_end, tool

FOUND = 8  # entities `find` lists
PEOPLE = 25  # people or companies `links` lists
EVENTS = 15  # press releases `events` lists
NAMED_IN = 10  # releases naming a person or another company that `links` lists

PROMPT = """You are an analyst assistant for the relations between companies listed in \
Sweden, the people who lead them and what the companies have announced. Today's date is \
{today}. You only see what was public up to and including that date.

You answer by following a knowledge graph with your tools. It was built from the press \
releases and the insider-trade register, and it links:
- a company to every spelling of its name in those sources
- a person to the companies where they hold a position or have reported trades, and to \
the parties closely associated with them
- a company to its press releases, each tagged with the kinds of event it announces: {events}
- a press release to the people and the other companies it names

Rules:
- Always use the tools before you answer. Use only what they return.
- Every tool takes a name as it is written in the question. If several match, it lists \
them, and you call it again with the id of the right one.
- The graph tells who is related to whom, which events a company announced and when. It \
holds no amounts, no text of a release and no figures of a report. When the question asks \
for those, give what the graph has (the date, the headline, the exact spellings) and say \
that the rest is in the press releases, the reports or the insider register.
- People are told apart by name only, so say "a person named ..." when one name is linked \
to several companies.
- Follow every claim with the source id of the result it comes from, in square brackets, \
for example [{prefix}1].
- If the graph does not hold what is asked: reply with {no_answer} on the first line, then \
one sentence on what is missing. Do not guess.
- Answer briefly, in the language of the question."""

RELATIONS = {
    "ROLE": "{a} is {position} of {b}",
    "TRADED": "{a} reported a trade in {b} ({nature}, {transaction_date})",
    "CLOSE_TO": "{a} is closely associated with {b}",
    "PUBLISHED": '{a} published the press release "{b}" on {date}',
    "ATTACHED": 'the press release "{a}" has the report "{b}" attached',
    "MENTIONS": 'the press release "{a}" of {date} names {b}',
}


# How a company's spellings are shown, by the source that uses them.
SPELLINGS = {
    "press": "in_press_releases",
    "register": "in_insider_register",
    "headline": "short_name_in_headlines",
}


def _unique(items: list) -> list:
    return list(dict.fromkeys(items))


def _words(text: str) -> list[str]:
    """The words to look a name up by: without the legal form, which sources write differently."""
    words = plain(text).split()
    return [w for w in words if w not in FORMS] or words


def _rank(node: Node, text: str, until: str) -> int:
    """How well a node's name fits what was asked for: 0 the same, 1 same words, 2 part of it."""
    asked, words = plain(text), set(_words(text))
    names = [plain(a.text) for a in node.known(until)]
    if asked in names or (
        node.kind == "company" and company_name(text) in map(company_name, names)
    ):
        return 0
    return 1 if any(words <= set(name.split()) for name in names) else 2


def _brief(node: Node, until: str) -> dict:
    """A node as the model sees it: its id, and how each source writes its name."""
    known = node.known(until)
    brief = {"id": node.key, "kind": node.kind, "name": node.label(until)}
    if node.kind == "company":
        for source, field in SPELLINGS.items():
            if spellings := _unique([a.text for a in known if a.source == source]):
                brief[field] = spellings
        if node.props.get("lei") and node.props["lei_since"] <= until:
            brief["lei"] = node.props["lei"]
    elif others := _unique([a.text for a in known if a.text != brief["name"]]):
        brief["also_written"] = others
    return brief


def _trades(links: list[Link]) -> dict:
    """Current trades among the given links, counted, with the first and last trade date."""
    dates = sorted(
        link.edge.props.get("transaction_date") or link.edge.published[:10]
        for link in links
        if link.edge.type == "TRADED" and link.edge.props.get("status") == "Aktuell"
    )
    if not dates:
        return {}
    return {"trades": len(dates), "first_trade": dates[0], "last_trade": dates[-1]}


def _sources(links: list[Link]) -> dict:
    """Where a company's facts are, from its links: what it has announced in press
    releases, by kind of event, and its current trades in the insider register, by the
    spelling of its name they are filed under."""
    kinds: dict[str, list[str]] = defaultdict(list)
    filed: Counter = Counter()
    for link in links:
        if link.node.kind == "release" and link.outward:
            for event in link.node.props["events"] or ["other_news"]:
                kinds[event].append(link.node.props["published"][:10])
        elif link.edge.type == "TRADED" and link.edge.props.get("status") == "Aktuell":
            # A graph built before the edges kept this field has trades without it.
            filed[link.edge.props.get("issuer") or "all spellings"] += 1
    found = {}
    if kinds:
        found["announced_in_press_releases"] = {
            event: {"count": len(dates), "latest": max(dates)}
            for event, dates in sorted(kinds.items())
        }
    if filed:
        found["trades_in_insider_register"] = dict(filed.most_common())
    return found


# A quoted value or a word in an SQL statement, the words that are not column names, and
# how many companies a query may name and still get notes. More than that is a query
# across companies, where a note per company is noise.
SQL_TOKEN = re.compile(r"'((?:[^']|'')*)'|([A-Za-z_]+)")
SQL_WORDS = frozenset(["lower", "upper", "trim", "like", "in", "not", "and", "or", "is", "collate"])
NOTED = 2


def _values(sql: str) -> dict[str, list[str]]:
    """The quoted values in an SQL statement, by the column each is compared with."""
    values: dict[str, list[str]] = defaultdict(list)
    column = ""
    for quoted, word in SQL_TOKEN.findall(sql):
        if not word:
            values[column].append(quoted.replace("''", "'"))
        elif word.lower() not in SQL_WORDS:
            column = word.lower()
    return values


def _covers(pattern: str, spelling: str) -> bool:
    """Whether a quoted SQL value, read as a LIKE pattern, covers a spelling."""
    parts = map(re.escape, pattern.split("%"))
    return re.fullmatch(".*".join(parts), spelling, re.IGNORECASE) is not None


def register_notes(store: GraphStore, sql: str, until: str) -> list[str]:
    """What the graph knows that a query of the insider register cannot show, about the
    companies the query names: spellings their trades are filed under that the query leaves
    out, and that a company's own share buybacks are press releases.

    The insider tool puts these beside its rows, so the relation is in front of the model
    where the mistake is made. Empty when the query names no company, or many. A query
    about one person's trades is not told about buybacks, which it cannot be mistaken for.
    """
    values = _values(sql)
    companies: dict[str, Node] = {}
    for value in values["issuer"]:
        text = value.replace("%", " ")
        words = _words(text)
        if len("".join(words)) < 3:
            continue
        for node in store.find(words, until, ("company",)):
            if _rank(node, text, until) < 2:
                companies[node.key] = node
    if len(companies) > NOTED:
        return []
    of_a_person = bool(values["person"] or values["notifier"])
    notes = []
    for node in companies.values():
        name, found = node.label(until), _sources(store.links(node.key, until))
        filed = found.get("trades_in_insider_register", {})
        left_out = [
            f"'{spelling}' ({count})"
            for spelling, count in filed.items()
            if not any(_covers(value, spelling) for value in values["issuer"])
        ]
        if left_out and len(left_out) < len(filed):
            notes.append(
                f"Trades in {name} are also filed under the issuer {' and '.join(left_out)}, "
                "which this query leaves out."
            )
        buybacks = found.get("announced_in_press_releases", {}).get("buyback")
        if buybacks and not of_a_person:
            n = buybacks["count"]
            releases = "1 press release" if n == 1 else f"{n} press releases"
            notes.append(
                f"{name} has announced share buybacks in {releases}, the latest on "
                f"{buybacks['latest']}. Shares a company buys back itself are in its press "
                "releases and not in this register."
            )
    return notes


class GraphSpecialist(Specialist):
    name = "graph"
    prefix = "G"
    summary = (
        "The knowledge graph: how companies, people and announcements are related, and "
        "where each fact is. For a company: every spelling of its name, which kinds of "
        "event it has announced in press releases (buyback, management change, "
        "acquisition, report and so on) with dates, and under which spellings its trades "
        "are filed in the insider register. Who holds which position in which company and "
        "where else, the parties closely associated with them, whom a press release names, "
        "and the chain of relations between two of them. Holds no amounts and no document "
        "text."
    )

    def __init__(self, store: GraphStore, model: BaseChatModel) -> None:
        self.store = store
        entity = {
            "type": "string",
            "description": "A company or a person: the name, or the id from an earlier result",
        }
        self.tools = [
            tool(
                "find",
                "Find a company or a person by name. Returns each match with its id and "
                "every spelling of the name in the press releases and the insider register. "
                "For a company also which kinds of event it has announced in press releases "
                "and how many insider trades are filed under each spelling.",
                {
                    "name": {"type": "string", "description": "The name, or part of it"},
                    "kind": {"type": "string", "enum": ["company", "person"]},
                },
                required=["name"],
            ),
            tool(
                "links",
                "List what a company or a person is related to. For a company: its people "
                "with their positions and the other companies they are linked to, the "
                "parties closely associated with them, how many events of each kind it has "
                "announced, and the companies named together with it. For a person: their "
                "companies and positions, closely associated parties, and the press "
                "releases that name them.",
                {"entity": entity},
                required=["entity"],
            ),
            tool(
                "events",
                "List the press releases of a company as dated events, newest first, with "
                "the kinds of event each announces and the people and companies it names.",
                {
                    "company": {"type": "string", "description": "The company: name or id"},
                    "type": {"type": "string", "enum": list(EVENT_TYPES)},
                    "since": {"type": "string", "description": "Earliest date, YYYY-MM-DD"},
                    "until": {"type": "string", "description": "Latest date, YYYY-MM-DD"},
                },
                required=["company"],
            ),
            tool(
                "path",
                "Find how two companies or people are connected: the shortest chain of "
                f"relations between them, of at most {MAX_HOPS} steps.",
                {"start": entity, "end": entity},
                required=["start", "end"],
            ),
        ]
        super().__init__(model)

    def system_prompt(self, today: str) -> str:
        return PROMPT.format(
            today=today,
            events=", ".join(EVENT_TYPES),
            prefix=self.prefix,
            no_answer=NO_ANSWER,
        )

    def call(self, name: str, args: dict, as_of: str | None, sources: Sources) -> dict:
        until = day_end(as_of) or NO_CUTOFF
        if name == "find":
            result = self._find(str(args.get("name", "")), args.get("kind"), until)
        elif name == "links":
            result = self._links(str(args.get("entity", "")), until)
        elif name == "events":
            result = self._events(args, until)
        elif name == "path":
            result = self._path(str(args.get("start", "")), str(args.get("end", "")), until)
        else:
            return {"error": f"unknown tool {name}"}
        if "error" in result or result.get("empty"):
            # Nothing found is not something to cite: the graph is built by rules, so
            # what it lacks may still stand in a press release.
            result.pop("empty", None)
            return result
        text = json.dumps(result, ensure_ascii=False)
        key = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        title = f"Knowledge graph: {name} {' '.join(str(v) for v in args.values())}".strip()
        source = sources.add(key, title=title, text=text, url="")
        return {"source": source.id} | result

    # --- looking a name up ---------------------------------------------------------------

    def _candidates(self, text: str, until: str, kinds: tuple[str, ...]) -> list[Node]:
        """The nodes a name may stand for, the best fit first."""
        if text.partition(":")[0] in NAMED:
            node = self.store.get(text)
            return [node] if node and node.known(until) else []
        words = _words(text)
        if not words:
            return []
        found = self.store.find(words, until, kinds)
        found.sort(key=lambda n: (_rank(n, text, until), n.label(until)))
        # "PPI" is also inside "Ramlösa Shipping". A name that has the words wins over those.
        whole = [n for n in found if _rank(n, text, until) < 2]
        return whole or found

    def _one(self, text: str, until: str, kinds: tuple[str, ...] = NAMED) -> Node | dict:
        """The one node a name stands for, or an error for the model to act on."""
        found = self._candidates(text, until, kinds)
        if not found:
            return {"error": f"nothing in the graph is called {text!r}. Try `find` with part of it"}
        best = _rank(found[0], text, until)
        if len(found) > 1 and _rank(found[1], text, until) == best:
            return {
                "error": f"several are called {text!r}. Call again with the id of one",
                "matches": [_brief(n, until) for n in found[:FOUND]],
            }
        return found[0]

    def _find(self, name: str, kind: str | None, until: str) -> dict:
        kinds = (kind,) if kind in NAMED else NAMED
        found = self._candidates(name, until, kinds)
        if not found:
            return {"entities": [], "note": "nothing by that name", "empty": True}
        result = {"entities": [_brief(n, until) for n in found[:FOUND]]}
        for node, entity in zip(found, result["entities"]):
            if node.kind == "company":
                entity |= _sources(self.store.links(node.key, until))
        if len(found) > FOUND:
            result["note"] = f"{len(found) - FOUND} more match. Give more of the name"
        return result

    # --- relations of one node -----------------------------------------------------------

    def _links(self, entity: str, until: str) -> dict:
        node = self._one(entity, until)
        if isinstance(node, dict):
            return node
        links = self.store.links(node.key, until)
        result = {"entity": _brief(node, until)}
        if node.kind == "company":
            result |= self._company(node, links, until)
        elif node.kind == "person":
            result |= self._person(node, links, until)
        else:
            people = [link.node for link in links if link.edge.type == "CLOSE_TO" and link.outward]
            companies = self.store.hop([p.key for p in people], ("ROLE", "TRADED"), until)
            result["closely_associated_with"] = [
                {
                    "person": _brief(p, until),
                    "companies": [c.label(until) for c in companies[p.key]],
                }
                for p in people
            ]
        return result

    def _company(self, node: Node, links: list[Link], until: str) -> dict:
        by_person = defaultdict(list)
        for link in links:
            if link.node.kind == "person" and link.edge.type in ("ROLE", "TRADED"):
                by_person[link.node.key].append(link)
        elsewhere = self.store.hop(list(by_person), ("ROLE", "TRADED"), until)
        people, parties = [], []
        for key, own in by_person.items():
            person = own[0].node
            roles = [link.edge.props["position"] for link in own if link.edge.type == "ROLE"]
            also = [c.label(until) for c in elsewhere[key] if c.key != node.key]
            entry = {"id": key, "name": person.label(until), "positions": _unique(roles)}
            people.append(entry | _trades(own) | ({"also_linked_to": also} if also else {}))
            spellings = {plain(a.text) for a in person.aliases}
            for link in own:
                notifier = link.edge.props.get("notifier") or ""
                if link.edge.type == "TRADED" and notifier and plain(notifier) not in spellings:
                    parties.append({"party": notifier, "to": entry["name"]})
        people.sort(key=lambda p: (-p.get("trades", 0), p["name"]))

        releases = [link.node for link in links if link.node.kind == "release" and link.outward]

        # Named together: in this company's own headlines, and in those of others.
        own = {r.key: r for r in releases}
        named = self.store.hop(list(own), ("MENTIONS",), until)
        together = [
            {
                "company": other.label(until),
                "id": other.key,
                "date": own[key].props["published"][:10],
                "headline": own[key].name,
                "published_by": node.label(until),
            }
            for key, others in named.items()
            for other in others
            if other.kind == "company"
        ]
        naming = {link.node.key: link.node for link in links if link.edge.type == "MENTIONS"}
        publishers = self.store.hop(list(naming), ("PUBLISHED",), until, outward=False)
        for key, release in naming.items():
            for publisher in publishers[key]:
                together.append(
                    {
                        "company": publisher.label(until),
                        "id": publisher.key,
                        "date": release.props["published"][:10],
                        "headline": release.name,
                        "published_by": publisher.label(until),
                    }
                )
        together.sort(key=lambda t: t["date"], reverse=True)

        result = {"people": people[:PEOPLE]}
        if len(people) > PEOPLE:
            result["more_people"] = len(people) - PEOPLE
        if parties:
            result["closely_associated_parties"] = _unique_dicts(parties)[:PEOPLE]
        result |= _sources(links)
        if together:
            result["named_together_with"] = together[:NAMED_IN]
        return result

    def _person(self, node: Node, links: list[Link], until: str) -> dict:
        by_company = defaultdict(list)
        for link in links:
            if link.node.kind == "company" and link.edge.type in ("ROLE", "TRADED"):
                by_company[link.node.key].append(link)
        companies = []
        for key, own in by_company.items():
            roles = [link.edge.props["position"] for link in own if link.edge.type == "ROLE"]
            entry = {"id": key, "name": own[0].node.label(until), "positions": _unique(roles)}
            companies.append(entry | _trades(own))
        parties = [
            link.node.label(until)
            for link in links
            if link.edge.type == "CLOSE_TO" and not link.outward
        ]
        naming = {
            link.node.key: link.node
            for link in links
            if link.edge.type == "MENTIONS" and link.node.kind == "release"
        }
        publishers = self.store.hop(list(naming), ("PUBLISHED",), until, outward=False)
        named_in = sorted(
            (
                {
                    "date": release.props["published"][:10],
                    "company": ", ".join(p.label(until) for p in publishers[key]),
                    "headline": release.name,
                    "events": release.props["events"],
                }
                for key, release in naming.items()
            ),
            key=lambda r: r["date"],
            reverse=True,
        )
        result = {"companies": sorted(companies, key=lambda c: c["name"])[:PEOPLE]}
        if parties:
            result["closely_associated_parties"] = _unique(parties)
        if named_in:
            result["named_in_press_releases"] = named_in[:NAMED_IN]
        return result

    # --- a company's announcements -------------------------------------------------------

    def _events(self, args: dict, until: str) -> dict:
        node = self._one(str(args.get("company", "")), until, ("company",))
        if isinstance(node, dict):
            return node
        kind = args.get("type")
        if kind and kind not in EVENT_TYPES:
            return {"error": f"unknown type {kind!r}. Choose from {', '.join(EVENT_TYPES)}"}
        # The earlier of the model's `until` and the server's date wins.
        cutoff = min(filter(None, [day_end(args.get("until")), until]))
        since = str(args.get("since") or "")
        releases = sorted(
            (
                link.node
                for link in self.store.links(node.key, cutoff, since)
                if link.node.kind == "release"
                and link.outward
                and (not kind or kind in link.node.props["events"])
            ),
            key=lambda r: r.props["published"],
            reverse=True,
        )
        result = {"company": _brief(node, until), "type": kind or "all", "count": len(releases)}
        if not releases:
            note = "No such event in the graph. A press release may still hold it: search them"
            return result | {"events": [], "note": note, "empty": True}
        shown = releases[:EVENTS]
        keys = [r.key for r in shown]
        named = self.store.hop(keys, ("MENTIONS",), until)
        attached = self.store.hop(keys, ("ATTACHED",), until)
        result["events"] = [
            {
                "date": r.props["published"][:10],
                "kinds": r.props["events"],
                "headline": r.name,
                "category": r.props["category"],
            }
            | ({"names": [n.label(until) for n in named[r.key]]} if named[r.key] else {})
            | ({"report_attached": True} if attached[r.key] else {})
            for r in shown
        ]
        result["note"] = (
            "Each event is a press release. What it says is in the press releases, and a "
            "report's figures are in the reports."
        )
        if len(releases) > EVENTS:
            result["note"] += f" Only the {EVENTS} newest are listed. Narrow the dates or the type."
        return result

    # --- how two nodes are connected ------------------------------------------------------

    def _path(self, start: str, end: str, until: str) -> dict:
        first, last = self._one(start, until), self._one(end, until)
        for node in (first, last):
            if isinstance(node, dict):
                return node
        chain = self.store.path(first.key, last.key, until)
        ends = {"start": _brief(first, until), "end": _brief(last, until)}
        if not chain:
            note = f"No chain of at most {MAX_HOPS} relations joins them in the graph"
            return ends | {"steps": [], "note": note, "empty": True}
        steps, at = [], first
        for link in chain:
            source, target = (at, link.node) if link.outward else (link.node, at)
            date = link.edge.published[:10]
            fields = {"position": "in a leading position", "nature": "", "transaction_date": date}
            fields |= {k: v for k, v in link.edge.props.items() if v not in (None, "")}
            steps.append(
                RELATIONS[link.edge.type].format(
                    a=source.label(until), b=target.label(until), date=date, **fields
                )
            )
            at = link.node
        return ends | {"steps": steps}


def _unique_dicts(items: list[dict]) -> list[dict]:
    seen = {json.dumps(item, sort_keys=True, ensure_ascii=False): item for item in items}
    return list(seen.values())
