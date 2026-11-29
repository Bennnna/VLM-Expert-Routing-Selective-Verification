"""Stage-2 Debate Verification modules (Section 3.3 and Equations C.4–C.8)."""

from __future__ import annotations

from vlm_routing.verification.anonymize import (
    ANONYMOUS_LABELS,
    anonymized_label_map,
    build_eligible_candidates,
    expert_to_label,
)
from vlm_routing.verification.contract import (
    ACTOR_FIELDS,
    JUDGE_FIELDS,
    build_review_prompt,
    parse_review_response,
    question_condition,
)
from vlm_routing.verification.engine import (
    PolicyExecutionResult,
    evaluate_all_policies_shared,
    execute_review_policy,
)
from vlm_routing.verification.patch import (
    CoordinateTag,
    crop_question_patch,
    parse_coordinate_tag,
)
from vlm_routing.verification.predicates import (
    broad_gate_activated,
    existential_predicate,
    is_object_consideration_query,
    nominal_phrase_predicate,
    normalize_answer_prefix,
    reviewer_support_consensus,
    selective_gate_activated,
    selective_replacement_indicator,
)

__all__ = [
    "ACTOR_FIELDS",
    "ANONYMOUS_LABELS",
    "CoordinateTag",
    "JUDGE_FIELDS",
    "PolicyExecutionResult",
    "anonymized_label_map",
    "broad_gate_activated",
    "build_eligible_candidates",
    "build_review_prompt",
    "crop_question_patch",
    "evaluate_all_policies_shared",
    "execute_review_policy",
    "existential_predicate",
    "expert_to_label",
    "is_object_consideration_query",
    "nominal_phrase_predicate",
    "normalize_answer_prefix",
    "parse_coordinate_tag",
    "parse_review_response",
    "question_condition",
    "reviewer_support_consensus",
    "selective_gate_activated",
    "selective_replacement_indicator",
]
