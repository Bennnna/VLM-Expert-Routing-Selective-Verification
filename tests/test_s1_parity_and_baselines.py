"""End-to-end parity tests against Supplementary File S1 (Tables 1–5 and Propositions 1–2)."""

from __future__ import annotations

import unittest

from vlm_routing.baselines.routers import (
    evaluate_form_classifiers_cv,
    evaluate_ridge_router_cv,
    evaluate_uniform_random,
)
from vlm_routing.evaluation.audit_s1 import load_s1_questions_and_scores, verify_s1_archive


class TestS1ParityAndBaselines(unittest.TestCase):
    def test_s1_archive_reproduces_tables_1_2_4_5(self) -> None:
        report = verify_s1_archive()
        self.assertEqual((report.n_eval_logs, report.n_icl_logs, report.n_dev_logs), (40, 6, 4))
        self.assertEqual(report.n_questions, 14650)
        self.assertEqual(report.n_candidate_calls, 43950)
        self.assertEqual(report.n_gate_activations, 159)
        self.assertEqual(report.n_existential_passing, 150)
        self.assertEqual(report.n_unique_review_calls, 1749)

        s1 = report.policy_metrics["stage1"]
        self.assertAlmostEqual(float(s1["spice"]), 0.5757, places=4)
        self.assertAlmostEqual(float(s1["binary_prefix"]), 0.7684, places=4)
        self.assertAlmostEqual(float(s1["rouge_l"]), 0.7556, places=4)

        ex2 = report.policy_metrics["exchange2"]
        self.assertAlmostEqual(float(ex2["spice"]), 0.5757, places=4)
        self.assertAlmostEqual(float(ex2["binary_prefix"]), 0.7684, places=4)
        self.assertAlmostEqual(float(ex2["rouge_l"]), 0.7554, places=4)
        self.assertEqual(ex2["replacements"], 38)

        self.assertEqual(report.policy_metrics["independent1"]["replacements"], 29)
        self.assertEqual(report.policy_metrics["independent2"]["replacements"], 29)
        self.assertEqual(report.policy_metrics["single"]["replacements"], 35)
        self.assertEqual(
            (report.exchange2_vs_stage1_open_gains, report.exchange2_vs_stage1_open_losses),
            (21, 16),
        )
        self.assertAlmostEqual(report.exchange2_vs_stage1_open_gain_sum, 3.1079, places=4)
        self.assertAlmostEqual(report.exchange2_vs_stage1_open_loss_sum, 3.0076, places=4)

    def test_table3_router_baselines_parity_from_s1(self) -> None:
        questions, by_policy = load_s1_questions_and_scores()
        expert_scores = {
            "2B": by_policy["fixed2B"],
            "4B": by_policy["fixed4B"],
            "8B": by_policy["fixed8B"],
        }

        uniform = evaluate_uniform_random(list(questions.keys()), expert_scores)
        self.assertAlmostEqual(uniform.spice, 0.4851, places=4)
        self.assertAlmostEqual(uniform.binary_prefix, 0.6539, places=4)
        self.assertAlmostEqual(uniform.rouge_l, 0.6411, places=4)

        form_vote, form_mean = evaluate_form_classifiers_cv(questions, expert_scores)
        self.assertEqual(form_vote.assignments, {"2B": 14650})
        self.assertEqual(form_mean.assignments, {"2B": 2922, "8B": 11728})
        self.assertAlmostEqual(form_mean.rouge_l, 0.7556, places=4)

        ridge = evaluate_ridge_router_cv(
            questions, expert_scores, by_policy["stage1"], bootstrap_draws=500, bootstrap_seed=1729
        )
        self.assertEqual(ridge.assignments, {"2B": 5707, "4B": 1578, "8B": 7365})
        self.assertAlmostEqual(ridge.spice, 0.5757, places=4)
        self.assertAlmostEqual(ridge.binary_prefix, 0.7563, places=4)
        self.assertAlmostEqual(ridge.rouge_l, 0.7462, places=4)
