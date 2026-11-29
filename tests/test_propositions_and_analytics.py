"""Unit tests for Propositions 1–2, Equation (3) decomposition, and Equation (C.10) Fréchet bounds."""

from __future__ import annotations

import unittest

from vlm_routing.evaluation.analytics import (
    clopper_pearson_zero_upper,
    cost_adjusted_utility,
    decompose_score_change,
    frechet_conjunction_bounds,
    min_zero_disagreement_samples,
    utility_difference_prop2,
)
from vlm_routing.routing.schedules import compute_schedule_budgets


class TestPropositionsAndAnalytics(unittest.TestCase):
    def test_proposition1_exact_40log_and_117qa_budgets(self) -> None:
        b40 = compute_schedule_budgets(
            n_total=14650,
            n_icl=2916,
            n_selective=159,
            n_existential=150,
            n_ex_distinct=2746,
            review_calls_per_item=5,
        )
        self.assertEqual(b40.d_full, 44745)
        self.assertEqual(b40.d_lazy, 18520)
        self.assertEqual(b40.d_short, 18475)
        self.assertEqual(b40.d_e4_first, 21062)
        self.assertEqual(b40.d_lower_bound, 18475)
        self.assertTrue(b40.short_is_optimal)
        self.assertEqual(b40.savings_lazy_to_short, 45)
        self.assertEqual(b40.savings_probe_order, 2587)

        b117 = compute_schedule_budgets(
            n_total=117,
            n_icl=39,
            n_selective=4,
            n_existential=4,
            n_ex_distinct=35,
            review_calls_per_item=5,
        )
        self.assertEqual(b117.d_full, 371)
        self.assertEqual(b117.d_lazy, 180)
        self.assertEqual(b117.d_short, 180)

    def test_equation3_decomposition_edge_cases(self) -> None:
        empty = decompose_score_change([0.0, 0.0], n_stratum=100)
        self.assertEqual(empty.n_non_neutral, 0)
        self.assertIsNone(empty.precision)
        self.assertIsNone(empty.break_even_threshold)
        self.assertEqual(empty.mean_delta, 0.0)

        gain_only = decompose_score_change([0.1714, 0.1385], n_stratum=40)
        self.assertEqual(gain_only.precision, 1.0)
        self.assertEqual(gain_only.break_even_threshold, 0.0)
        self.assertAlmostEqual(gain_only.s_plus, 0.1714 + 0.1385, places=10)
        self.assertAlmostEqual(gain_only.s_bar_plus, (0.1714 + 0.1385) / 2, places=10)
        self.assertAlmostEqual(gain_only.mean_delta, (0.1714 + 0.1385) / 40, places=10)

        loss_only = decompose_score_change([-0.2, -0.1], n_stratum=40)
        self.assertEqual(loss_only.precision, 0.0)
        self.assertEqual(loss_only.break_even_threshold, 1.0)
        self.assertAlmostEqual(loss_only.s_minus, 0.3, places=10)
        self.assertAlmostEqual(loss_only.s_bar_minus, 0.15, places=10)
        self.assertAlmostEqual(loss_only.mean_delta, -0.3 / 40, places=10)

    def test_frechet_and_proposition2_bounds(self) -> None:
        fb = frechet_conjunction_bounds([0.6, 0.4, 0.3], [0.9, 0.85, 0.8])
        self.assertEqual(fb.l_lower, 0.0)
        self.assertAlmostEqual(fb.l_upper, 0.3, places=10)
        self.assertAlmostEqual(fb.g_lower, 0.55, places=10)
        self.assertAlmostEqual(fb.g_upper, 0.8, places=10)

        diff = utility_difference_prop2(z_g=150 / 14650, s_bar_d=0.0, d_1=3, d_2=5, lam=0.001)
        self.assertLess(diff, 0.0)

        self.assertEqual(min_zero_disagreement_samples(0.10, 0.05), 29)
        self.assertGreater(clopper_pearson_zero_upper(28, 0.05), 0.10)
        self.assertLessEqual(clopper_pearson_zero_upper(29, 0.05), 0.10)

        u_s1 = 1000.0 * cost_adjusted_utility(0.7556123, 1.0, 0.0010)
        self.assertAlmostEqual(u_s1, 754.6123, places=4)
