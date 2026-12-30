"""The knowledge graph: the three sources as companies, people and documents with the
relations between them.

The store keeps each source in its own table, and nothing there says that the register's
"SAAB Aktiebolag" and the press releases' "Saab AB" are one company, or that a buyback is
something a company announced in a press release. This module builds those links from the
store, with rules and no model:

    nodes   company   one per company, whatever each source calls it
            person    a person in a leading position, from the insider register
            party     someone closely associated with such a person, often a holding company
            release   a press release, tagged with the kinds of event it announces
            report    a report PDF

    edges   company -PUBLISHED-> release       release -ATTACHED-> report
            person  -ROLE-> company            person  -TRADED-> company (one per register row)
            party   -CLOSE_TO-> person         release -MENTIONS-> person or company

Every edge and every spelling carries the time it became public. A query as of a date
follows only what was public then, so the point-in-time rule holds in the graph too.

The graph is saved as one file, `data/graph.json`. It is derived from the store, so it
can always be rebuilt, and a graph database is filled from the same object.

    uv run python -m disclosures.graph          # build, save, and load the graph store
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from .config import Settings
from .store import TRADES_TABLE

KINDS = ("company", "person", "party", "release", "report")
EDGES = ("PUBLISHED", "ATTACHED", "ROLE", "TRADED", "CLOSE_TO", "MENTIONS")

# Words that say what legal form a company has. Sources differ on whether they write them.
FORMS = frozenset(["ab", "aktiebolag", "aktiebolaget", "publ", "plc", "asa", "oyj", "abp", "ltd"])

# What a trade edge keeps of its register row. Amounts are summed in SQL, not here.
TRADE_FIELDS = (
    "issuer",
    "position",
    "notifier",
    "closely_associated",
    "nature",
    "instrument_type",
    "transaction_date",
    "volume",
    "volume_unit",
    "price",
    "currency",
    "status",
)

# Kinds of event a press release announces, from the exchange's category and the headline.
REPORT_CATEGORIES = (
    "interimsrapport",
    "halvårsrapport",
    "kvartalsrapport",
    "bokslutskommuniké",
    "bokslut och verksamhetsberättelse",
    "årsredovisning",
)
CATEGORY_EVENTS = {
    "förändringar i återköpta aktier": "buyback",
    "ändring av styrelse/ledning/revisor": "management_change",
    "insiderinformation": "inside_information",
    "kallelse till årsstämma": "general_meeting",
    "kommuniké från årsstämma": "general_meeting",
    "offentligt uppköpserbjudande": "takeover_bid",
    "flaggningsanmälan": "major_holding",
    "totalt antal rösträtter och kapital": "share_capital",
} | dict.fromkeys(REPORT_CATEGORIES, "report")
_ROLE = (
    r"\b(vd|verkställande direktör|koncernchef|ceo|cfo|finanschef|finansdirektör|ekonomichef"
    r"|styrelseordförande|ordförande|chief \w+ officer|chairman)\b"
)
_CHANGE = (
    r"\b(utser|utsedd|utsett|utses|ny|nya|lämnar|avgår|tillträder|rekryterar|tillförordnad"
    r"|appoints?|appointed|new|resigns?|steps down)\b"
)
HEADLINE_EVENTS = {
    "buyback": r"återköp|förvärv av egna|share buy-?back|repurchase",
    "acquisition": r"\bförvärv(?! av egna)|\bacquir|\bacquisition",
    "share_issue": r"nyemission|företrädesemission|riktad emission|\bemitterar aktier|share issue",
    "order": r"\border\b|\borders\b|ramavtal|kontrakt|tilldelas",
    "forecast": r"prognos|vinstvarn|profit warning|\bguidance\b",
    "dividend": r"utdelning|dividend",
    "general_meeting": r"bolagsstämma|årsstämma|general meeting",
    "nomination_committee": r"valberedning|nomination committee",
    "takeover_bid": r"uppköpserbjudande|budpliktsbud|offentligt erbjudande|public offer",
}
EVENT_TYPES = tuple(dict.fromkeys([*CATEGORY_EVENTS.values(), *HEADLINE_EVENTS]))

GROUP_WORDS = frozenset(["group", "holding", "holdings", "gruppen", "koncernen", "investment"])

# A company name must be this distinctive to be looked for in the headlines of other
# companies' releases. "Investor" is a company, and a word in many English headlines.
MIN_NAME = 5  # letters, for a name of one word
COMMON = frozenset(
    ["group", "holding", "invest", "investor", "nordic", "sweden", "capital", "media", "the"]
)
EXCHANGE = "nasdaq stockholm"  # named in every listing notice, and no party to anything


def plain(text: str) -> str:
    """Lower case, with punctuation and odd spacing removed: 'Per- Åhlgren' -> 'per åhlgren'."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    return " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())


def company_name(text: str) -> str:
    """A company name without its legal form: 'SAAB Aktiebolag' and 'Saab AB' -> 'saab'.

    The news service moves the first words of some names behind a comma ('Volvo, AB',
    'Hennes & Mauritz AB, H & M'), so they are moved back first.
    """
    head, comma, tail = text.rpartition(",")
    words = plain(f"{tail} {head}" if comma else text).split()
    return " ".join(w for w in words if w not in FORMS) or " ".join(words)


def slug(text: str) -> str:
    return text.replace(" ", "-")


def events(category: str, headline: str) -> list[str]:
    """The kinds of event a release announces. A release can announce several, or none."""
    found = []
    by_category = CATEGORY_EVENTS.get(plain_category(category))
    if by_category:
        found.append(by_category)
    lower = unicodedata.normalize("NFKC", headline).replace("\u00ad", "").lower()
    for event, pattern in HEADLINE_EVENTS.items():
        if re.search(pattern, lower):
            found.append(event)
    if re.search(_ROLE, lower) and re.search(_CHANGE, lower):
        found.append("management_change")
    return list(dict.fromkeys(found))


def plain_category(category: str) -> str:
    """The exchange's category in lower case, with its sub-division in brackets cut off."""
    lower = " ".join(unicodedata.normalize("NFKC", category).lower().split())
    return next((c for c in REPORT_CATEGORIES if lower.startswith(c)), lower)


@dataclass(frozen=True)
class Alias:
    """One spelling of a name, and when that spelling first became public."""

    text: str
    source: str  # "press", "register", or "headline" for a short name used in headlines
    since: str  # ISO 8601, UTC


@dataclass
class Node:
    key: str  # unique in the graph, e.g. "company:549300..." or "person:anna-berg"
    kind: str  # one of KINDS
    name: str  # for a release or a report: its headline
    aliases: list[Alias] = field(default_factory=list)  # the preferred spelling first
    props: dict = field(default_factory=dict)

    def known(self, until: str) -> list[Alias]:
        """The spellings that were public at `until`."""
        return [a for a in self.aliases if a.since <= until]

    def label(self, until: str) -> str:
        """What to call the node as of `until`: a later name change must not show."""
        known = self.known(until)
        return known[0].text if known else self.name


@dataclass(frozen=True)
class Edge:
    key: str  # unique in the graph, the same from one build to the next
    type: str  # one of EDGES
    source: str  # node key
    target: str  # node key
    published: str  # when the relation became public, ISO 8601 UTC
    props: dict = field(default_factory=dict)


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    version: str = ""  # of the file it was loaded from, empty when built in memory

    def counts(self) -> dict[str, int]:
        kinds = Counter(n.kind for n in self.nodes.values())
        types = Counter(e.type for e in self.edges)
        return dict(sorted(kinds.items())) | dict(sorted(types.items()))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "nodes": [
                {
                    "key": n.key,
                    "kind": n.kind,
                    "name": n.name,
                    "aliases": [[a.text, a.source, a.since] for a in n.aliases],
                    "props": n.props,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "key": e.key,
                    "type": e.type,
                    "source": e.source,
                    "target": e.target,
                    "published": e.published,
                    "props": e.props,
                }
                for e in self.edges
            ],
        }
        path.write_text(json.dumps(body, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Graph:
        body = json.loads(path.read_text(encoding="utf-8"))
        nodes = {
            n["key"]: Node(
                n["key"], n["kind"], n["name"], [Alias(*a) for a in n["aliases"]], n["props"]
            )
            for n in body["nodes"]
        }
        return cls(nodes, [Edge(**e) for e in body["edges"]], graph_version(path))


def graph_version(path: Path) -> str:
    """Fingerprint of the graph file: it changes whenever the graph does."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


class _Groups:
    """Union-find: puts things in one group when a chain of pairs joins them."""

    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, a, b) -> None:
        self.parent[self.find(a)] = self.find(b)


def _aliases(seen: dict[tuple[str, str], list[str]]) -> list[Alias]:
    """Spellings as aliases: the press releases' first, then the most used."""
    order = sorted(seen.items(), key=lambda kv: (kv[0][1] != "press", -len(kv[1]), kv[0][0]))
    return [Alias(text, source, min(times)) for (text, source), times in order]


def _core(name: str) -> str:
    """A company name without the words that say it is a group: 'prisjakt group' -> 'prisjakt'."""
    return " ".join(w for w in name.split() if w not in GROUP_WORDS) or name


def _alike(a: str, b: str) -> bool:
    """Two company names that are one name written differently, such as 'balco' and
    'balco group', or 'tochtech' and 'touchtech'."""
    first, second = a.split(), b.split()
    if set(first) <= set(second) or set(second) <= set(first):
        return True
    if first[0] == second[0] and len(first[0]) >= 4:
        return True
    return SequenceMatcher(None, a, b).ratio() >= 0.8


def _lei_names(trades: list[dict]) -> set[tuple[str, str]]:
    """The (LEI, name) pairs of the register that can be trusted to be one company.

    Both fields are typed by whoever files the notification, and both go wrong: one LEI
    stands beside forty different companies, and a company beside the LEI of its bank. So
    a LEI belongs to the name it is most often filed with, if that is at least half of its
    rows. Another name filed with it is the same company only when it is written alike, or
    when it was filed more than once and never with any other LEI, as after a name change.
    A LEI with no such name is not used at all.
    """
    pairs = Counter((t["lei"], company_name(t["issuer"])) for t in trades if t["lei"])
    per_lei: dict = defaultdict(Counter)
    per_name: Counter = Counter()
    for (lei, name), n in pairs.items():
        per_lei[lei][name] += n
        per_name[name] += n
    people = {plain(t["person"]) for t in trades}
    trusted = set()
    for lei, names in per_lei.items():
        owner, rows = max(names.items(), key=lambda kv: (kv[1], per_name[kv[0]], kv[0]))
        if rows * 2 < sum(names.values()):
            continue
        for name, n in names.items():
            only_here = n >= 2 and n == per_name[name] and name not in people
            if name == owner or _alike(name, owner) or only_here:
                trusted.add((lei, name))
    return trusted


_ACRONYM = re.compile(r"(?<![\w&])[A-ZÅÄÖ]{2,6}(?![\w&]|-\d)")  # not a product code: BI-1808


def _in_order(letters: str, text: str) -> bool:
    """Whether the letters occur in `text` in that order: 'sbb' in 'samhällsbyggnadsbolaget'."""
    rest = iter(text)
    return all(letter in rest for letter in letters)


def _short_names(releases: list[dict]) -> dict[str, Alias]:
    """The short name a company goes by in its own headlines, such as SBB or SEB.

    Kept when it stands in at least three of the company's headlines and a quarter of
    them, begins like the company's name and has its letters in the name in that order.
    That leaves out the other capitals of a headline (MSEK, USD, a product name).
    """
    headlines: dict = defaultdict(list)
    for r in releases:
        headlines[r["company"]].append((r["published"], r["headline"]))
    found = {}
    for company, own in headlines.items():
        name = plain(company)
        times: dict = defaultdict(list)
        for published, headline in own:
            for short in set(_ACRONYM.findall(headline)):
                times[short].append(published)
        for short, seen in times.items():
            letters = short.lower()
            fits = (
                letters[0] == name[0] and _in_order(letters, name) and letters not in name.split()
            )
            if fits and len(seen) >= 3 and len(seen) * 4 >= len(own):
                found[company_name(company)] = Alias(short, "headline", min(seen))
    return found


def _companies(releases: list[dict], trades: list[dict]) -> tuple[dict[str, Node], dict[str, str]]:
    """One node per company, and the node key of every name without its legal form.

    Two spellings are one company when they are the same name once the legal form is
    taken away, or when the register files them under the same LEI code (see `_lei_names`).
    """
    trusted = _lei_names(trades)
    groups = _Groups()
    for lei, name in trusted:
        groups.join(("lei", lei), ("name", name))
    press = {company_name(r["company"]) for r in releases}
    register = {company_name(t["issuer"]) for t in trades}
    for name in press:
        groups.find(("name", name))
    # "Prisjakt Group AB" in the press releases is "Prisjakt AB" in the register. Names
    # that differ by such a word only are joined when each is known to one source alone,
    # so two listed companies are never merged this way.
    by_core: dict = defaultdict(set)
    for name in register - press:
        by_core[_core(name)].add(name)
    for name in press - register:
        for other in by_core.get(_core(name), ()):
            groups.join(("name", name), ("name", other))

    seen: dict = defaultdict(lambda: defaultdict(list))  # group -> (spelling, source) -> times
    leis: dict = defaultdict(Counter)
    lei_since: dict = {}
    for r in releases:
        group = groups.find(("name", company_name(r["company"])))
        seen[group][(r["company"], "press")].append(r["published"])
    for t in trades:
        name = company_name(t["issuer"])
        group = groups.find(("name", name))
        seen[group][(t["issuer"], "register")].append(t["published"])
        if (t["lei"], name) in trusted:
            leis[group][t["lei"]] += 1
            lei_since[group] = min(lei_since.get(group, t["published"]), t["published"])

    short = _short_names(releases)
    nodes, by_name = {}, {}
    for group, spellings in seen.items():
        aliases = _aliases(spellings)
        names = sorted({company_name(a.text) for a in aliases})
        lei = leis[group].most_common(1)[0][0] if leis[group] else ""
        key = f"company:{lei or slug(names[0])}"
        props = {"lei": lei, "lei_since": lei_since[group]} if lei else {}
        aliases += [short[name] for name in names if name in short]
        nodes[key] = Node(key, "company", aliases[0].text, aliases, props)
        by_name.update(dict.fromkeys(names, key))
    return nodes, by_name


def _same_person(a: str, b: str) -> bool:
    """'karl åberg' and 'karl gunnar åberg': one leaves out a middle name of the other."""
    short, long = sorted((a.split(), b.split()), key=len)
    return short[0] == long[0] and short[-1] == long[-1] and set(short) < set(long)


def _people(trades: list[dict], company_of: dict[str, str]) -> tuple[dict[str, Node], dict]:
    """One node per person, and the node key of every plain name.

    The register has no id for a person, so people are told apart by name. Two spellings
    in the same company are one person when they differ by a middle name only.
    """
    groups = _Groups()
    in_company: dict = defaultdict(set)
    for t in trades:
        name = plain(t["person"])
        groups.find(name)
        in_company[company_of[company_name(t["issuer"])]].add(name)
    for names in in_company.values():
        ordered = sorted(names)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 :]:
                if len(a.split()) != len(b.split()) and _same_person(a, b):
                    groups.join(a, b)

    seen: dict = defaultdict(lambda: defaultdict(list))
    for t in trades:
        seen[groups.find(plain(t["person"]))][(t["person"], "register")].append(t["published"])
    nodes, by_name = {}, {}
    for spellings in seen.values():
        # The fullest spelling names the person, so a middle name is never lost.
        aliases = sorted(_aliases(spellings), key=lambda a: -len(plain(a.text).split()))
        names = [plain(a.text) for a in aliases]
        key = f"person:{slug(names[0])}"
        nodes[key] = Node(key, "person", aliases[0].text, aliases)
        by_name.update(dict.fromkeys(names, key))
    return nodes, by_name


def _trade_key(trade: dict, seen: Counter) -> str:
    """The register has no row id, so a row is known by its content, and a second
    identical row by its count."""
    digest = hashlib.sha1(
        json.dumps(trade, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()[:16]
    seen[digest] += 1
    return f"trade:{digest}-{seen[digest]}"


def _searchable(node: Node) -> list[str]:
    """The spellings of a company that are distinctive enough to look for in a headline:
    the name without its legal form, of two words or more, or one word that is not short."""
    found = []
    for alias in node.aliases:
        words = [w.strip(",.;:()") for w in alias.text.split()]
        words = [w for w in words if w and plain(w) not in FORMS]
        name = " ".join(words)
        if not [w for w in words if plain(w) not in COMMON] or name.islower():
            continue
        if plain(name) == EXCHANGE:
            continue
        if (len(words) >= 2 and len(name) > MIN_NAME) or len(name) >= MIN_NAME:
            found.append(name)
    return found


def _mention_pattern(names: list[str]) -> re.Pattern | None:
    """One pattern for all the names, longest first, each as whole words.

    A genitive s may follow ("Skanskas"). Another capitalised word may not, unless it is
    a legal form: "Volvo Cars" is not AB Volvo.
    """
    if not names:
        return None
    ordered = sorted(set(names), key=len, reverse=True)
    forms = "|".join(sorted(FORMS))
    return re.compile(
        r"(?<!\w)(" + "|".join(re.escape(n) for n in ordered) + r")(?::?s)?(?!\w)"
        rf"(?!\s+(?!(?i:{forms})\b)[A-ZÅÄÖ])"
    )


def _rows(con: sqlite3.Connection, sql: str) -> list[dict]:
    cursor = con.execute(sql)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


def build(con: sqlite3.Connection) -> Graph:
    """The graph of everything in the store."""
    releases = _rows(con, "SELECT * FROM releases ORDER BY id")
    reports = _rows(con, "SELECT * FROM reports ORDER BY id")
    trades = _rows(con, f"SELECT * FROM {TRADES_TABLE} ORDER BY published")

    graph = Graph()
    companies, company_of = _companies(releases, trades)
    people, person_of = _people(trades, company_of)
    graph.nodes.update(companies)
    graph.nodes.update(people)

    # The insider register: roles, trades and closely associated parties.
    roles: dict = {}
    close: dict = {}
    party_names: dict = defaultdict(lambda: defaultdict(list))
    seen_rows: Counter = Counter()
    for t in trades:
        person = person_of[plain(t["person"])]
        company = company_of[company_name(t["issuer"])]
        graph.edges.append(
            Edge(
                _trade_key(t, seen_rows),
                "TRADED",
                person,
                company,
                t["published"],
                {name: t[name] for name in TRADE_FIELDS},
            )
        )
        if t["position"]:
            role = (person, company, t["position"])
            roles[role] = min(roles.get(role, t["published"]), t["published"])
        notifier = plain(t["notifier"])
        if not notifier or person_of.get(notifier) == person:
            continue
        # The party may itself be a listed company or a person in the register.
        party = company_of.get(company_name(t["notifier"])) or person_of.get(notifier)
        if not party:
            party = f"party:{slug(notifier)}"
            party_names[party][(t["notifier"], "register")].append(t["published"])
        pair = (party, person)
        close[pair] = min(close.get(pair, t["published"]), t["published"])
    for party, spellings in party_names.items():
        aliases = _aliases(spellings)
        graph.nodes[party] = Node(party, "party", aliases[0].text, aliases)
    for (person, company, position), since in roles.items():
        key = f"role:{person}>{company}>{plain(position)}"
        graph.edges.append(Edge(key, "ROLE", person, company, since, {"position": position}))
    for (party, person), since in close.items():
        graph.edges.append(Edge(f"close:{party}>{person}", "CLOSE_TO", party, person, since))

    # When each person first appeared in the register for each company: a release naming
    # them is linked to them from that moment, not before.
    insider_since: dict = defaultdict(dict)
    for (person, company, _), since in roles.items():
        known = insider_since[company].get(person, since)
        insider_since[company][person] = min(known, since)
    company_since = {key: min(a.since for a in node.aliases) for key, node in companies.items()}
    names = {name: key for key, node in companies.items() for name in _searchable(node)}
    ambiguous = {
        name for key, node in companies.items() for name in _searchable(node) if names[name] != key
    }
    named = _mention_pattern([n for n in names if n not in ambiguous])

    # Press releases and reports, and who and what the releases name.
    for r in releases:
        company = company_of[company_name(r["company"])]
        key = f"release:{r['id']}"
        props = {
            "headline": r["headline"],
            "category": r["category"],
            "events": events(r["category"], r["headline"]),
            "published": r["published"],
            "url": r["url"],
        }
        graph.nodes[key] = Node(key, "release", r["headline"], props=props)
        graph.edges.append(Edge(f"published:{r['id']}", "PUBLISHED", company, key, r["published"]))

        text = unicodedata.normalize("NFKC", f"{r['headline']}\n{r['text'] or ''}")
        text = text.replace("\u00ad", "")
        lower = plain(text)
        for person, since in insider_since[company].items():
            if any(f" {plain(a.text)} " in f" {lower} " for a in graph.nodes[person].aliases):
                at = max(r["published"], since)
                edge_key = f"mentions:{r['id']}>{person}"
                graph.edges.append(Edge(edge_key, "MENTIONS", key, person, at))
        # Other companies are looked for in the headline only. In the body nearly every
        # release names a bank or says "Investor Relations", which links nothing.
        headline = unicodedata.normalize("NFKC", r["headline"]).replace("\u00ad", "")
        others = {names[m.group(1)] for m in named.finditer(headline)} if named else set()
        for other in sorted(others - {company}):
            at = max(r["published"], company_since[other])
            graph.edges.append(Edge(f"mentions:{r['id']}>{other}", "MENTIONS", key, other, at))

    for r in reports:
        key = f"report:{r['id']}"
        props = {
            "headline": r["headline"],
            "category": r["category"],
            "published": r["published"],
            "url": r["url"],
        }
        release = f"release:{r['release_id']}"
        company = company_of.get(company_name(r["company"]))
        if release in graph.nodes:
            edge = Edge(f"attached:{r['id']}", "ATTACHED", release, key, r["published"])
        elif company:  # a report whose release is not stored hangs on its company
            edge = Edge(f"published:{r['id']}", "PUBLISHED", company, key, r["published"])
        else:
            continue
        graph.nodes[key] = Node(key, "report", r["headline"], props=props)
        graph.edges.append(edge)
    return graph


def rebuild(con: sqlite3.Connection, path: Path) -> Graph:
    """Bring the graph file up to date with the store."""
    graph = build(con)
    graph.save(path)
    graph.version = graph_version(path)
    return graph


def main() -> None:
    from . import store
    from .cloud.graph import graph_store

    ap = argparse.ArgumentParser(description="Build the knowledge graph from the SQLite store.")
    ap.parse_args()
    cfg = Settings()
    graph = rebuild(store.connect(cfg.db_path), cfg.graph_path)
    print(f"graph: {graph.counts()}")
    graph_store(cfg, graph).load(graph)
    print(f"loaded into the {cfg.graph_store} graph store")


if __name__ == "__main__":
    main()
