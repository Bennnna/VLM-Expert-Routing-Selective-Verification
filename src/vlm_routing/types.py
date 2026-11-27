"""Core immutable data models and type definitions matching Section 3 notation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ExpertId = Literal["2B", "4B", "8B"]
EXPERT_POOL: tuple[ExpertId, ...] = ("2B", "4B", "8B")
EXPERT_PRIORITY: tuple[ExpertId, ...] = ("8B", "4B", "2B")

QuestionForm = Literal["open", "binary"]
BinaryLabel = Literal["Yes", "No"]
AnonymousLabel = Literal["A", "B", "C"]
SelectionChoice = Literal["A", "B", "C", "ABSTAIN"]
ReviewRole = Literal["SINGLE", "A", "B", "JUDGE"]
QuestionCondition = Literal["EGO_CONSIDERATION", "SCENE_DESCRIPTION"]
OrdinalLevel = Literal["LOW", "MEDIUM", "HIGH"]
SufficiencyDecision = Literal["SUFFICIENT", "INSUFFICIENT"]


@dataclass(frozen=True)
class QueryItem:
    """Single VQA query item with benchmark task category and optional clean candidates."""

    qa_id: str
    question: str
    category: str
    group_id: str = ""
    scene_id: str = ""
    image_path: str | None = None
    image_sha256: str | None = None
    direct_answers: dict[ExpertId, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ReviewPolicySpec:
    """Formal triple (V_pi, l_max(pi), e_pi) parameterizing a Stage-2 review policy (Section 3.4)."""

    name: str
    roles: tuple[Literal["SINGLE", "A", "B"], ...]
    rounds: Literal[1, 2]
    peer_exchange: bool

    def __post_init__(self) -> None:
        if self.peer_exchange and (self.roles != ("A", "B") or self.rounds != 2):
            raise ValueError(
                "Peer exchange (e_pi=1) is defined only when V_pi=(A, B) and l_max(pi)=2."
            )

    @property
    def review_calls(self) -> int:
        """Exact call budget d_pi = |V_pi| * l_max(pi) + 1 per executed review."""
        return len(self.roles) * self.rounds + 1


POLICIES: dict[str, ReviewPolicySpec] = {
    "single": ReviewPolicySpec(name="single", roles=("SINGLE",), rounds=1, peer_exchange=False),
    "independent1": ReviewPolicySpec(
        name="independent1", roles=("A", "B"), rounds=1, peer_exchange=False
    ),
    "independent2": ReviewPolicySpec(
        name="independent2", roles=("A", "B"), rounds=2, peer_exchange=False
    ),
    "exchange2": ReviewPolicySpec(
        name="exchange2", roles=("A", "B"), rounds=2, peer_exchange=True
    ),
}


@dataclass(frozen=True)
class GenerationOutput:
    """Deterministic greedy-decoding output from a VLM backend."""

    text: str
    finish_reason: str = "eos"
    input_tokens: int = 0
    output_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ContractParseResult:
    """Output of deterministic contract parsers Pi_V and Pi_J (Equation C.6)."""

    status: Literal["parsed", "contract_failure"]
    format: Literal["json", "labelled_lines", "none"]
    fields: dict[str, str]
    issues: tuple[str, ...]
    selection: SelectionChoice


@dataclass(frozen=True)
class ReviewCallRecord:
    """Single Stage-2 Actor/Single/Judge call record."""

    qa_id: str
    call_id: str
    role: ReviewRole
    prompt: str
    history: list[dict[str, Any]]
    response: GenerationOutput
    parsed: ContractParseResult
    seconds: float = 0.0
