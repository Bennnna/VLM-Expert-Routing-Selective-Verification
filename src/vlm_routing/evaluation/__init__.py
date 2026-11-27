"""Evaluation metrics, formal analytical decompositions, and S1 offline audit."""

from __future__ import annotations

from vlm_routing.evaluation.analytics import (
    FrechetBounds,
    ScoreDecomposition,
    clopper_pearson_zero_upper,
    cost_adjusted_utility,
    decompose_score_change,
    frechet_conjunction_bounds,
    min_zero_disagreement_samples,
    utility_difference_prop2,
)
from vlm_routing.evaluation.audit_s1 import S1AuditReport, verify_s1_archive
from vlm_routing.evaluation.interventions import (
    ImageInterventionMode,
    apply_image_intervention,
    reword_question_template,
    shuffled_scene_index,
    verify_rewording_form_invariance,
)
from vlm_routing.evaluation.metrics import (
    binary_prefix_accuracy,
    compute_rouge_l,
    compute_spice,
    paired_log_bootstrap_delta,
)

__all__ = [
    "FrechetBounds",
    "ImageInterventionMode",
    "S1AuditReport",
    "ScoreDecomposition",
    "apply_image_intervention",
    "binary_prefix_accuracy",
    "clopper_pearson_zero_upper",
    "compute_rouge_l",
    "compute_spice",
    "cost_adjusted_utility",
    "decompose_score_change",
    "frechet_conjunction_bounds",
    "min_zero_disagreement_samples",
    "paired_log_bootstrap_delta",
    "reword_question_template",
    "shuffled_scene_index",
    "utility_difference_prop2",
    "verify_rewording_form_invariance",
    "verify_s1_archive",
]
