"""Zero-call activation gates and lexical replacement predicates (Equations C.5, C.7, C.8)."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence

from vlm_routing.routing.stage1 import classify_question_form, parse_binary_label
from vlm_routing.types import AnonymousLabel, ExpertId, QuestionForm, SelectionChoice

PREFIX_PATTERN: re.Pattern[str] = re.compile(r"^(?:answer\s*:\s*|a\s*:\s*)", re.IGNORECASE)
FINITE_VERB_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:is|are|was|were|be|been|being|have|has|had|do|does|did|"
    r"can|could|should|would|will|may|might|must|"
    r"appear|appears|indicate|indicates|show|shows|stop|stops|"
    r"proceed|proceeds|move|moves|wait|waits|turn|turns)\b",
    re.IGNORECASE,
)
EXISTENTIAL_PATTERN: re.Pattern[str] = re.compile(r"^there\s+(?:is|are|was|were)\b", re.IGNORECASE)


def normalize_answer_prefix(answer: str) -> str:
    """Trim whitespace and strip at most one leading case-insensitive ``Answer:`` / ``A:`` prefix."""
    return PREFIX_PATTERN.sub("", answer.strip(), count=1)


def nominal_phrase_predicate(answer_8b: str) -> bool:
    """Zero-call lexical predicate NP(a_8) (Appendix B and Equation C.7)."""
    return FINITE_VERB_PATTERN.search(normalize_answer_prefix(answer_8b)) is None


def existential_predicate(answer_4b: str) -> bool:
    """Zero-call lexical predicate EX(a_4) (Appendix B and Equation C.8)."""
    return EXISTENTIAL_PATTERN.match(normalize_answer_prefix(answer_4b)) is not None


def is_object_consideration_query(question: str) -> bool:
    """Zero-call object-consideration indicator phi_obj(q) (Section 3.4)."""
    q_lower = question.lower()
    return ("should consider" in q_lower) or (
        "necessary" in q_lower and "into account" in q_lower
    )


def broad_gate_activated(
    question: str,
    direct_answers: Mapping[ExpertId, str],
    icl_answers: Collection[str],
    *,
    input_form: QuestionForm | None = None,
) -> bool:
    """Zero-call broad activation indicator G_B(q) (Equation C.5)."""
    form = input_form if input_form is not None else classify_question_form(question)
    if form == "binary":
        if not is_object_consideration_query(question):
            return False
        lab_2b = parse_binary_label(direct_answers["2B"])
        lab_8b = parse_binary_label(direct_answers["8B"])
        return lab_2b is not None and lab_8b is not None and lab_2b != lab_8b
    return direct_answers["2B"] in icl_answers


def selective_gate_activated(
    question: str,
    direct_answers: Mapping[ExpertId, str],
    icl_answers: Collection[str],
    *,
    input_form: QuestionForm | None = None,
) -> bool:
    """Zero-call selective format-and-consensus activation gate G_S(q) (Equation C.7)."""
    form = input_form if input_form is not None else classify_question_form(question)
    return (
        form == "open"
        and direct_answers["2B"] in icl_answers
        and nominal_phrase_predicate(direct_answers["8B"])
    )


def reviewer_support_consensus(
    final_round_supports: Sequence[SelectionChoice],
    target_label: AnonymousLabel,
) -> bool:
    """Zero-call reviewer-support operator SUP_pi(q, kappa_4) (Equation C.8)."""
    return bool(final_round_supports) and all(
        choice == target_label for choice in final_round_supports
    )


def selective_replacement_indicator(
    *,
    gate_active: bool,
    answer_4b: str,
    final_round_supports: Sequence[SelectionChoice],
    judge_selection: SelectionChoice,
    target_label: AnonymousLabel,
    eligible_labels: Collection[AnonymousLabel],
) -> bool:
    """Selective replacement indicator R_pi(q) (Equation C.8)."""
    return (
        gate_active
        and existential_predicate(answer_4b)
        and reviewer_support_consensus(final_round_supports, target_label)
        and judge_selection == target_label
        and target_label in eligible_labels
    )
