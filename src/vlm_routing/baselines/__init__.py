"""Question-only routing comparators evaluated in Section 4.2 and Table 3."""

from __future__ import annotations

from vlm_routing.baselines.routers import (
    RouterBaselineReport,
    evaluate_all_table3_baselines,
    evaluate_form_classifiers_cv,
    evaluate_nearest_neighbor_tfidf,
    evaluate_ridge_router_cv,
    evaluate_uniform_random,
    tokenize_terms,
)

__all__ = [
    "RouterBaselineReport",
    "evaluate_all_table3_baselines",
    "evaluate_form_classifiers_cv",
    "evaluate_nearest_neighbor_tfidf",
    "evaluate_ridge_router_cv",
    "evaluate_uniform_random",
    "tokenize_terms",
]
