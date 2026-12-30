"""Graph store: where the knowledge graph is queried.

The graph specialist never writes a query of its own. It calls the four questions below,
and every one of them takes the question's date and follows only what was public then:

    find    the companies, people or parties with a spelling that holds given words
    links   every relation of one node, with the node at the other end
    hop     from several nodes at once, the nodes that relations of given types lead to
    path    the shortest chain of relations between two nodes

Locally the graph file is loaded into memory. In the cloud the daily job writes the same
graph to Neo4j, where each question is one Cypher query, so service instances stay
stateless. Both stores answer alike, and one set of tests runs against both.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Protocol

from ..config import Settings
from ..graph import EDGES, KINDS, Alias, Edge, Graph, Node, plain

NO_CUTOFF = "9999-12-31T23:59:59Z"
MAX_HOPS = 4  # relations in the longest chain `path` looks for
BATCH = 1000  # nodes or edges written to Neo4j in one statement
NAMED = ("company", "person", "party")  # the kinds of node that `find` looks among


@dataclass(frozen=True)
class Link:
    """One relation of a node, seen from that node."""

    edge: Edge
    node: Node  # at the other end
    outward: bool  # the edge points away from the node the question was about


class GraphStore(Protocol):
    def load(self, graph: Graph) -> None:
        """Make the store hold exactly `graph`."""
        ...

    def counts(self) -> dict[str, int]:
        """Nodes and edges in the store."""
        ...

    def get(self, key: str) -> Node | None: ...

    def find(self, words: list[str], until: str, kinds: tuple[str, ...] = NAMED) -> list[Node]:
        """Nodes with a spelling, public at `until`, that holds every one of `words`."""
        ...

    def links(self, key: str, until: str, since: str = "") -> list[Link]:
        """The relations of one node that became public from `since` to `until`."""
        ...

    def hop(
        self, keys: list[str], types: tuple[str, ...], until: str, outward: bool = True
    ) -> dict[str, list[Node]]:
        """For each of the given nodes: the nodes its edges of these types point to, or
        with `outward` false the nodes whose edges point to it."""
        ...

    def path(self, start: str, end: str, until: str) -> list[Link] | None:
        """The shortest chain of at most MAX_HOPS relations from `start` to `end`.

        Each link holds the next node of the chain. None when there is no such chain.
        """
        ...


class MemoryGraph:
    """The graph in this process, as loaded from the graph file."""

    def __init__(self, graph: Graph | None = None) -> None:
        self.load(graph or Graph())

    def load(self, graph: Graph) -> None:
        self.graph = graph
        self.version = graph.version
        self.at: dict[str, list[tuple[Edge, str, bool]]] = defaultdict(list)
        for edge in graph.edges:
            self.at[edge.source].append((edge, edge.target, True))
            self.at[edge.target].append((edge, edge.source, False))

    def counts(self) -> dict[str, int]:
        return {"nodes": len(self.graph.nodes), "edges": len(self.graph.edges)}

    def get(self, key: str) -> Node | None:
        return self.graph.nodes.get(key)

    def find(self, words: list[str], until: str, kinds: tuple[str, ...] = NAMED) -> list[Node]:
        return [
            node
            for node in self.graph.nodes.values()
            if node.kind in kinds
            and any(all(w in plain(a.text) for w in words) for a in node.known(until))
        ]

    def links(self, key: str, until: str, since: str = "") -> list[Link]:
        return [
            Link(edge, self.graph.nodes[other], outward)
            for edge, other, outward in self.at.get(key, [])
            if since <= edge.published <= until
        ]

    def hop(
        self, keys: list[str], types: tuple[str, ...], until: str, outward: bool = True
    ) -> dict[str, list[Node]]:
        found = {}
        for key in keys:
            links = self.links(key, until)
            nodes = {
                link.node.key: link.node
                for link in links
                if link.edge.type in types and link.outward == outward
            }
            found[key] = list(nodes.values())
        return found

    def path(self, start: str, end: str, until: str) -> list[Link] | None:
        if start not in self.graph.nodes or end not in self.graph.nodes:
            return None
        came: dict[str, tuple[str, Link] | None] = {start: None}
        queue = deque([(start, 0)])
        while queue:
            key, hops = queue.popleft()
            if key == end:
                chain = []
                while came[key] is not None:
                    key, link = came[key]
                    chain.append(link)
                return chain[::-1]
            if hops == MAX_HOPS:
                continue
            for link in self.links(key, until):
                if link.node.key not in came:
                    came[link.node.key] = (key, link)
                    queue.append((link.node.key, hops + 1))
        return None


def _properties(node: Node) -> dict:
    """A node as Neo4j stores it: properties are plain values or lists of them, so the
    spellings become four lists that run in parallel."""
    return {
        **node.props,
        "key": node.key,
        "kind": node.kind,
        "name": node.name,
        "names": [a.text for a in node.aliases],
        "plain": [plain(a.text) for a in node.aliases],
        "sources": [a.source for a in node.aliases],
        "since": [a.since for a in node.aliases],
    }


def _node(properties) -> Node:
    props = dict(properties)
    spellings = zip(props.pop("names", []), props.pop("sources", []), props.pop("since", []))
    aliases = [Alias(text, source, since) for text, source, since in spellings]
    for internal in ("plain", "build"):
        props.pop(internal, None)
    return Node(props.pop("key"), props.pop("kind"), props.pop("name"), aliases, props)


def _edge(kind: str, source: str, target: str, properties) -> Edge:
    props = dict(properties)
    props.pop("build", None)
    return Edge(props.pop("key"), kind, source, target, props.pop("published"), props)


class Neo4jGraph:
    """The graph in a Neo4j database.

    Every node has the label Entity and a label for its kind, such as Company. The edge
    types are those of `disclosures.graph`. All queries are fixed here and take their
    values as parameters, the question's date among them.
    """

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j") -> None:
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=15)
        self.database = database

    def close(self) -> None:
        self.driver.close()

    def _run(self, query: str, **parameters) -> list:
        return self.driver.execute_query(query, parameters, database_=self.database).records

    def load(self, graph: Graph) -> None:
        """Write `graph` over what is stored, then remove what it no longer holds.

        Nodes and edges are matched on their keys and marked with this load's number.
        Whatever still carries an older number afterwards is deleted, so a query during
        the load never meets an empty graph.
        """
        build = time.time_ns()
        self._run(
            "CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (n:Entity) REQUIRE n.key IS UNIQUE"
        )
        by_kind: dict[str, list[dict]] = defaultdict(list)
        for node in graph.nodes.values():
            by_kind[node.kind].append(_properties(node))
        for kind in KINDS:  # the label is from a fixed list, never from the data
            for rows in _batches(by_kind[kind]):
                self._run(
                    f"UNWIND $rows AS row MERGE (n:Entity {{key: row.key}}) "
                    f"SET n = row, n.build = $build, n:{kind.capitalize()}",
                    rows=rows,
                    build=build,
                )
        by_type: dict[str, list[dict]] = defaultdict(list)
        for edge in graph.edges:
            properties = {k: v for k, v in edge.props.items() if v is not None}
            properties |= {"key": edge.key, "published": edge.published}
            by_type[edge.type].append(
                {"source": edge.source, "target": edge.target, "key": edge.key, "props": properties}
            )
        for kind in EDGES:
            for rows in _batches(by_type[kind]):
                self._run(
                    "UNWIND $rows AS row "
                    "MATCH (a:Entity {key: row.source}), (b:Entity {key: row.target}) "
                    f"MERGE (a)-[r:{kind} {{key: row.key}}]->(b) "
                    "SET r = row.props, r.build = $build",
                    rows=rows,
                    build=build,
                )
        self._run("MATCH ()-[r]->() WHERE r.build <> $build DELETE r", build=build)
        self._run("MATCH (n:Entity) WHERE n.build <> $build DETACH DELETE n", build=build)

    def counts(self) -> dict[str, int]:
        nodes = self._run("MATCH (n:Entity) RETURN count(n) AS n")[0]["n"]
        edges = self._run("MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS n")[0]["n"]
        return {"nodes": nodes, "edges": edges}

    def get(self, key: str) -> Node | None:
        found = self._run("MATCH (n:Entity {key: $key}) RETURN n", key=key)
        return _node(found[0]["n"]) if found else None

    def find(self, words: list[str], until: str, kinds: tuple[str, ...] = NAMED) -> list[Node]:
        found = self._run(
            "MATCH (n:Entity) WHERE n.kind IN $kinds AND any(i IN range(0, size(n.plain) - 1) "
            "WHERE n.since[i] <= $until AND all(w IN $words WHERE n.plain[i] CONTAINS w)) "
            "RETURN n",
            kinds=list(kinds),
            words=words,
            until=until,
        )
        return [_node(record["n"]) for record in found]

    def links(self, key: str, until: str, since: str = "") -> list[Link]:
        found = self._run(
            "MATCH (n:Entity {key: $key})-[r]-(m:Entity) "
            "WHERE r.published <= $until AND r.published >= $since "
            "RETURN type(r) AS type, properties(r) AS r, m, startNode(r) = n AS outward",
            key=key,
            until=until,
            since=since,
        )
        links = []
        for record in found:
            other = _node(record["m"])
            ends = (key, other.key) if record["outward"] else (other.key, key)
            links.append(Link(_edge(record["type"], *ends, record["r"]), other, record["outward"]))
        return links

    def hop(
        self, keys: list[str], types: tuple[str, ...], until: str, outward: bool = True
    ) -> dict[str, list[Node]]:
        pattern = "(a:Entity)-[r]->(b:Entity)" if outward else "(a:Entity)<-[r]-(b:Entity)"
        found = self._run(
            f"MATCH {pattern} "
            "WHERE a.key IN $keys AND type(r) IN $types AND r.published <= $until "
            "RETURN DISTINCT a.key AS key, b",
            keys=keys,
            types=list(types),
            until=until,
        )
        reached: dict[str, list[Node]] = {key: [] for key in keys}
        for record in found:
            reached[record["key"]].append(_node(record["b"]))
        return reached

    def path(self, start: str, end: str, until: str) -> list[Link] | None:
        if start == end:
            return [] if self.get(start) else None
        found = self._run(
            "MATCH (a:Entity {key: $start}), (b:Entity {key: $end}) "
            f"MATCH p = shortestPath((a)-[*..{MAX_HOPS}]-(b)) "
            "WHERE all(r IN relationships(p) WHERE r.published <= $until) "
            "RETURN p",
            start=start,
            end=end,
            until=until,
        )
        if not found:
            return None
        chain, at = [], start
        for rel in found[0]["p"].relationships:
            source, target = rel.start_node["key"], rel.end_node["key"]
            outward = source == at
            other = rel.end_node if outward else rel.start_node
            chain.append(Link(_edge(rel.type, source, target, rel), _node(other), outward))
            at = other["key"]
        return chain


def _batches(rows: list[dict]):
    for start in range(0, len(rows), BATCH):
        yield rows[start : start + BATCH]


def graph_store(cfg: Settings, graph: Graph | None = None) -> GraphStore | None:
    """The configured graph store. With "files" it holds `graph`, or the graph file when
    none is given, and is None when that file has not been built yet."""
    if cfg.graph_store == "files":
        if graph is None and not cfg.graph_path.exists():
            return None
        return MemoryGraph(graph or Graph.load(cfg.graph_path))
    if cfg.graph_store == "neo4j":
        if not cfg.neo4j_uri:
            raise ValueError("GRAPH_STORE=neo4j needs NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD")
        return Neo4jGraph(cfg.neo4j_uri, cfg.neo4j_user, cfg.neo4j_password, cfg.neo4j_database)
    raise ValueError(f"unknown GRAPH_STORE {cfg.graph_store!r}. Add it in {__name__}")
