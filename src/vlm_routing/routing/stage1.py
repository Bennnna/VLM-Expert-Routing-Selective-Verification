"""Stage-1 Question-Granular Allocation and Context Decoupling prompt builder (Equations 1–2)."""

from __future__ import annotations

import re
from pathlib import Path

from vlm_routing.types import BinaryLabel, ExpertId, QuestionForm

# Ordered case-insensitive regular expressions matching Appendix B and Equation (2).
REQUEST_PATTERN: re.Pattern[str] = re.compile(
    r"^\s*(?:can|could|would|will)\s+you\s+(?:describe|explain|tell|list|identify|name)\b",
    re.IGNORECASE,
)
BINARY_PATTERN: re.Pattern[str] = re.compile(
    r"^\s*(?:is|are|am|was|were|do|does|did|has|have|had|can|could|should|would|will|must|may|might)\b",
    re.IGNORECASE,
)
OPEN_PATTERN: re.Pattern[str] = re.compile(
    r"^\s*(?:what|where|which|why|when|how|describe|list|identify|name|explain)\b",
    re.IGNORECASE,
)
LABEL_PATTERN: re.Pattern[str] = re.compile(
    r"^\s*(?:(?:a|answer):\s*)?(yes|no)(?=[\s.,;:!?]|$)",
    re.IGNORECASE,
)

_DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parents[3] / "configs/prompts/expert_prompt.txt"


def question_form_indicators(question: str) -> tuple[int, int, int]:
    """Return zero-call deterministic indicators (phi_req(q), phi_bin(q), phi_open(q))."""
    phi_req = int(REQUEST_PATTERN.match(question) is not None)
    phi_bin = int(BINARY_PATTERN.match(question) is not None)
    phi_open = int(OPEN_PATTERN.match(question) is not None)
    return phi_req, phi_bin, phi_open


def classify_question_form(question: str) -> QuestionForm:
    """Zero-call question-form classifier F(q) in {open, binary} (Equation 2).

    Evaluates REQUEST first, BINARY second, and OPEN third from the first
    non-whitespace character ignoring case.
    """
    phi_req, phi_bin, phi_open = question_form_indicators(question)
    if phi_req == 1 or (phi_bin == 0 and phi_open == 1):
        return "open"
    return "binary"


def select_stage1_expert(question: str) -> ExpertId:
    """Zero-call Stage-1 expert selector M_E(q) (Equation 2).

    Maps open-form questions to 2B and all other forms to 8B.
    """
    return "2B" if classify_question_form(question) == "open" else "8B"


def parse_binary_label(answer: str) -> BinaryLabel | None:
    """Zero-call initial Yes/No parser L(a_m) in {Yes, No, None} (Section 3.4)."""
    match = LABEL_PATTERN.match(answer)
    if match is None:
        return None
    return "Yes" if match.group(1).lower() == "yes" else "No"


def load_expert_prompt_template(template_path: Path | None = None) -> str:
    """Load the verbatim six-shot expert prompt template (Appendix B)."""
    path = template_path or _DEFAULT_TEMPLATE_PATH
    return path.read_text(encoding="utf-8")


def build_expert_prompt(
    question: str,
    question_type: str,
    debate_observations: str = "",
    *,
    template: str | None = None,
) -> str:
    """Deterministic prompt constructor P(I_q, q, C, D) text payload (Equation 1).

    Under Context Decoupling, ``debate_observations`` is empty (D = empty set).
    """
    tpl = template if template is not None else load_expert_prompt_template()
    return tpl.format(
        debate_observations=debate_observations,
        question_type=question_type.upper(),
        question=question,
    )
