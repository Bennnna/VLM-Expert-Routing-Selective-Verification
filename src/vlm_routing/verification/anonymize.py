"""Deterministic SHA-256 candidate anonymization and eligibility filtering (Equation C.4)."""

from __future__ import annotations

import hashlib
from typing import Any

from vlm_routing.routing.stage1 import classify_question_form, parse_binary_label
from vlm_routing.types import (
    EXPERT_PRIORITY,
    AnonymousLabel,
    ExpertId,
    QuestionForm,
)

ANONYMOUS_LABELS: tuple[AnonymousLabel, ...] = ("A", "B", "C")


def anonymized_label_map(qa_id: str) -> dict[AnonymousLabel, ExpertId]:
    """Deterministic per-question permutation mapping (A, B, C) -> {2B, 4B, 8B}.

    Sorts the checkpoint tags ``2B``, ``4B``, and ``8B`` by the SHA-256 hex
    digest of ``f"{qa_id}|{tag}"`` (UTF-8) and maps the sorted triple
    positionally to ``("A", "B", "C")`` prior to eligibility filtering.
    """
    ordered = sorted(
        EXPERT_PRIORITY,
        key=lambda tag: hashlib.sha256(f"{qa_id}|{tag}".encode()).hexdigest(),
    )
    return dict(zip(ANONYMOUS_LABELS, ordered, strict=True))


def expert_to_label(qa_id: str) -> dict[ExpertId, AnonymousLabel]:
    """Inverse mapping {2B, 4B, 8B} -> {A, B, C} (kappa_m in Equation C.4)."""
    return {expert: cid for cid, expert in anonymized_label_map(qa_id).items()}


def build_eligible_candidates(
    qa_id: str,
    question: str,
    direct_answers: dict[ExpertId, str],
    *,
    input_form: QuestionForm | None = None,
) -> list[dict[str, Any]]:
    """Construct the eligible anonymized candidate set K_elig(q) (Equation C.4).

    Labels are fixed via :func:`anonymized_label_map` *before* filtering so
    dropping an ineligible binary candidate never shifts surviving identifiers.
    """
    form = input_form if input_form is not None else classify_question_form(question)
    label_map = anonymized_label_map(qa_id)
    eligible: list[dict[str, Any]] = []
    for cid in ANONYMOUS_LABELS:
        expert = label_map[cid]
        answer = direct_answers[expert]
        parsed_label = parse_binary_label(answer)
        if form == "binary" and parsed_label is None:
            continue
        eligible.append(
            {
                "candidate": cid,
                "answer": answer,
                "initial_label": parsed_label.upper() if parsed_label is not None else None,
            }
        )
    return eligible
