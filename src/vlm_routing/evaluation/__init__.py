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
from vlm_routing.evaluation.metrics import binary_prefix_accuracy, paired_log_bootstrap_delta

__all__ = [
    "FrechetBounds",
    "S1AuditReport",
    "ScoreDecomposition",
    "binary_prefix_accuracy",
    "clopper_pearson_zero_upper",
    "cost_adjusted_utility",
    "decompose_score_change",
    "frechet_conjunction_bounds",
    "min_zero_disagreement_samples",
    "paired_log_bootstrap_delta",
    "utility_difference_prop2",
    "verify_s1_archive",
]
