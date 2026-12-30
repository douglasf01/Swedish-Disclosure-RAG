"""The two assistant designs and the agents they are built from.

base.py         sources, findings, the tool loop and the citation check
documents.py    press and reports specialists: search an index
insider.py      insider specialist: writes SQL against the trade register
knowledge.py    graph specialist: follows the relations in the knowledge graph
followup.py     rewrites a follow-up question so that it stands on its own
supervisor.py   plans which specialist gets which task, then reviews what they found
judge.py        combines their findings into one answer
graph.py        `MultiAgent`: the LangGraph graph that runs supervisor, specialists and judge
single.py       `SingleAgent`: one model holding every specialist's tools, the comparison
"""

from .base import REFUSAL, REFUSAL_SV, Finding, Source, Specialist
from .documents import PressSpecialist, ReportsSpecialist
from .followup import Turn
from .graph import Answer, MultiAgent
from .insider import InsiderSpecialist
from .knowledge import GraphSpecialist
from .single import Direct, SingleAgent

__all__ = [
    "REFUSAL",
    "REFUSAL_SV",
    "Answer",
    "Direct",
    "Finding",
    "GraphSpecialist",
    "InsiderSpecialist",
    "MultiAgent",
    "PressSpecialist",
    "ReportsSpecialist",
    "SingleAgent",
    "Source",
    "Specialist",
    "Turn",
]
