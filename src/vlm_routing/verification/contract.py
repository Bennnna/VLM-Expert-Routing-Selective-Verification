"""Stage-2 review prompt builder and strict contract parsers U_v, U_j (Equation C.6)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vlm_routing.routing.stage1 import classify_question_form
from vlm_routing.types import (
    AnonymousLabel,
    ContractParseResult,
    ExpertId,
    QuestionCondition,
    QuestionForm,
    ReviewRole,
    SelectionChoice,
)
from vlm_routing.verification.anonymize import (
    build_eligible_candidates,
    expert_to_label,
)

ACTOR_FIELDS: tuple[str, ...] = (
    "TARGET_OBJECT",
    "QUESTION_CONDITION",
    "OBSERVATIONS",
    "COUNTEREVIDENCE",
    "SUPPORT",
    "UNCERTAINTY",
)
JUDGE_FIELDS: tuple[str, ...] = (
    "TARGET_OBJECT",
    "QUESTION_CONDITION",
    "EVIDENCE_ASSESSMENT",
    "SELECTED_CANDIDATE",
    "REASON",
)

_TEMPLATES_PATH = (
    Path(__file__).resolve().parents[3] / "configs/prompts/review_prompt_templates.json"
)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


def load_review_prompt_templates(path: Path | None = None) -> dict[str, str]:
    """Load the verbatim Agent A_1, Agent A_2, Single Agent A_0, and Judge J prompt templates (Appendix B)."""
    tpl_path = path or _TEMPLATES_PATH
    return json.loads(tpl_path.read_text(encoding="utf-8"))


def question_condition(
    question: str,
    *,
    input_form: QuestionForm | None = None,
) -> QuestionCondition:
    """Map question form to the Stage-2 contract condition."""
    form = input_form if input_form is not None else classify_question_form(question)
    return "EGO_CONSIDERATION" if form == "binary" else "SCENE_DESCRIPTION"


def build_review_prompt(
    *,
    qa_id: str,
    question: str,
    direct_answers: dict[ExpertId, str],
    baseline_model: ExpertId,
    geometry: dict[str, Any],
    role: ReviewRole,
    prior_proposals: Sequence[dict[str, Any]],
    input_form: QuestionForm | None = None,
    templates: dict[str, str] | None = None,
) -> str:
    """Build the exact reviewer/Judge prompt payload matching Appendix B and S1 records."""
    form = input_form if input_form is not None else classify_question_form(question)
    pool = build_eligible_candidates(qa_id, question, direct_answers, input_form=form)
    first_stage_cid = expert_to_label(qa_id)[baseline_model]

    payload = {
        "original_question": question,
        "question_condition": question_condition(question, input_form=form),
        "input_geometry": geometry,
        "candidate_answers_unverified": pool,
        "first_stage_candidate": first_stage_cid,
        "prior_proposals_unverified": list(prior_proposals),
    }
    tpl_map = templates if templates is not None else load_review_prompt_templates()
    return tpl_map[role].replace("{input_json}", json.dumps(payload, ensure_ascii=False))


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_review_response(
    text: str,
    expected_condition: QuestionCondition,
    allowed_labels: Sequence[AnonymousLabel],
    role: ReviewRole,
    *,
    finish_reason: str = "eos",
) -> ContractParseResult:
    """Deterministic zero-call contract parser U_v / U_j (Equation C.6).

    Validates exact field schema, non-empty string values, exact
    ``QUESTION_CONDITION`` match, end-of-sequence completion, and membership of
    the support/selection choice in ``allowed_labels + ['ABSTAIN']``. Any
    violation forces ``status='contract_failure'`` and ``selection='ABSTAIN'``.
    """
    fields = JUDGE_FIELDS if role == "JUDGE" else ACTOR_FIELDS
    issues: list[str] = []
    parsed_vals: dict[str, Any] | None = None
    fmt: str = "none"

    stripped = text.strip()
    if stripped.startswith("```"):
        fenced = _FENCED_BLOCK_RE.fullmatch(stripped)
        if fenced is not None:
            stripped = fenced.group(1).strip()

    try:
        candidate_obj = json.loads(stripped, object_pairs_hook=_reject_duplicate_keys)
        if isinstance(candidate_obj, dict):
            parsed_vals = candidate_obj
            fmt = "json"
    except (ValueError, TypeError):
        pass

    if parsed_vals is None:
        pattern = re.compile(r"(?m)^(" + "|".join(fields) + r"):[ \t]*")
        matches = list(pattern.finditer(stripped))
        parts: dict[str, list[str]] = {field: [] for field in fields}
        for idx, match in enumerate(matches):
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(stripped)
            parts[match.group(1)].append(stripped[match.end() : end].strip())
        if all(len(parts[field]) == 1 for field in fields):
            parsed_vals = {field: parts[field][0] for field in fields}
            fmt = "labelled_lines"

    if parsed_vals is None:
        issues.append("invalid_serialization")
        parsed_vals = {}

    if set(parsed_vals.keys()) != set(fields):
        issues.append("missing_or_extra_fields")

    if any(
        not isinstance(parsed_vals.get(field), str) or not str(parsed_vals.get(field, "")).strip()
        for field in fields
    ):
        issues.append("empty_or_wrong_field_type")

    if parsed_vals.get("QUESTION_CONDITION") != expected_condition:
        issues.append("question_condition_mismatch")

    selection_key = "SELECTED_CANDIDATE" if role == "JUDGE" else "SUPPORT"
    raw_selection = parsed_vals.get(selection_key)
    valid_choices: tuple[str, ...] = (*allowed_labels, "ABSTAIN")
    if raw_selection not in valid_choices:
        issues.append("invalid_or_ineligible_selection")

    if finish_reason != "eos":
        issues.append("incomplete_generation")

    if not issues:
        final_selection: SelectionChoice = raw_selection  # type: ignore[assignment]
        clean_fields = {k: str(v) for k, v in parsed_vals.items()}
        return ContractParseResult(
            status="parsed",
            format=fmt,  # type: ignore[arg-type]
            fields=clean_fields,
            issues=(),
            selection=final_selection,
        )

    return ContractParseResult(
        status="contract_failure",
        format=fmt,  # type: ignore[arg-type]
        fields={k: str(v) for k, v in parsed_vals.items() if isinstance(v, str)},
        issues=tuple(issues),
        selection="ABSTAIN",
    )
