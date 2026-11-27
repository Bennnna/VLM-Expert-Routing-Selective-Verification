"""Unit tests for checkpoint registry, 1-NN TF-IDF, §4.5.4/§4.5.6 controls, SPICE guard, and CLI runners."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from vlm_routing.backends.huggingface import load_checkpoint_registry
from vlm_routing.baselines.routers import evaluate_nearest_neighbor_tfidf
from vlm_routing.cli import main as cli_main
from vlm_routing.evaluation.interventions import (
    apply_image_intervention,
    reword_question_template,
    shuffled_scene_index,
    verify_rewording_form_invariance,
)
from vlm_routing.evaluation.metrics import compute_spice


class TestCheckpointRegistry(unittest.TestCase):
    def test_all_four_pinned_appendix_a_revisions_load(self) -> None:
        reg = load_checkpoint_registry()
        self.assertEqual(set(reg.keys()), {"2B", "4B", "8B", "llava"})
        self.assertEqual(reg["2B"]["revision"], "89644892e4d85e24eaac8bacfd4f463576704203")
        self.assertEqual(reg["4B"]["revision"], "ebb281ec70b05090aa6165b016eac8ec08e71b17")
        self.assertEqual(reg["8B"]["revision"], "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
        self.assertEqual(reg["llava"]["repo_id"], "llava-hf/llava-v1.6-vicuna-7b-hf")
        self.assertEqual(reg["llava"]["revision"], "c916e6cdcd760b4cecd1dd4907f84ac649f93b23")


class TestNearestNeighborTfidf(unittest.TestCase):
    def test_disjoint_dev_eval_assignment_and_fallback(self) -> None:
        dev_q = {
            "d1": {"question": "What are objects to the front of the ego car?", "group_id": "dev_log_1"},
            "d2": {"question": "Is <c1,CAM_FRONT,100,200> a traffic sign?", "group_id": "dev_log_2"},
            "d3": {"question": "Is <c2,CAM_FRONT,100,200> a barrier?", "group_id": "dev_log_3"},
        }
        dev_scores = {
            "2B": {"d1": {"rouge_l": 0.9}, "d2": {"rouge_l": 0.2}, "d3": {"rouge_l": 0.2}},
            "4B": {"d1": {"rouge_l": 0.4}, "d2": {"rouge_l": 0.4}, "d3": {"rouge_l": 0.4}},
            "8B": {"d1": {"rouge_l": 0.3}, "d2": {"rouge_l": 0.9}, "d3": {"rouge_l": 0.9}},
        }
        eval_q = {
            "e1": {"question": "What objects appear to the front of ego car?", "group_id": "eval_log_1"},
            "e2": {"question": "Unseen token sequence xyzzy", "group_id": "eval_log_1"},
        }
        eval_scores = {
            "2B": {
                "e1": {"spice": 0.8, "yes_no_prefix_accuracy": None, "rouge_l": 0.8},
                "e2": {"spice": None, "yes_no_prefix_accuracy": 0.0, "rouge_l": 0.3},
            },
            "4B": {
                "e1": {"spice": 0.5, "yes_no_prefix_accuracy": None, "rouge_l": 0.5},
                "e2": {"spice": None, "yes_no_prefix_accuracy": 0.5, "rouge_l": 0.5},
            },
            "8B": {
                "e1": {"spice": 0.4, "yes_no_prefix_accuracy": None, "rouge_l": 0.4},
                "e2": {"spice": None, "yes_no_prefix_accuracy": 1.0, "rouge_l": 0.9},
            },
        }
        rep, choices = evaluate_nearest_neighbor_tfidf(dev_q, dev_scores, eval_q, eval_scores)
        self.assertEqual(choices["e1"], "2B")  # nearest neighbor d1 won by 2B
        self.assertEqual(choices["e2"], "8B")  # 0 similarity -> fallback majority winner 8B
        self.assertAlmostEqual(rep.spice, 0.8)
        self.assertAlmostEqual(rep.binary_prefix, 1.0)
        self.assertAlmostEqual(rep.rouge_l, 0.85)

    def test_overlapping_logs_raise(self) -> None:
        q = {"q1": {"question": "What is ahead?", "group_id": "shared_log"}}
        s = {"2B": {"q1": {"rouge_l": 1.0}}, "4B": {"q1": {"rouge_l": 0.0}}, "8B": {"q1": {"rouge_l": 0.0}}}
        with self.assertRaises(ValueError):
            evaluate_nearest_neighbor_tfidf(q, s, q, s)


class TestInterventionsAndRewording(unittest.TestCase):
    def test_image_interventions_original_blank_shuffled(self) -> None:
        img_a = Image.new("RGB", (64, 32), (10, 20, 30))
        img_b = Image.new("RGB", (64, 32), (200, 210, 220))
        self.assertEqual(apply_image_intervention(img_a, "original").getpixel((0, 0)), (10, 20, 30))
        blank = apply_image_intervention(img_a, "blank")
        self.assertEqual(blank.size, (64, 32))
        self.assertEqual(blank.getpixel((0, 0)), (0, 0, 0))
        shuf = apply_image_intervention(img_a, "shuffled", shuffled_image=img_b)
        self.assertEqual(shuf.getpixel((0, 0)), (200, 210, 220))

        # Section 4.5.4 derangement: (s + 19) mod 39 has no fixed points
        mapped = [shuffled_scene_index(s, 39, offset=19) for s in range(39)]
        self.assertEqual(len(set(mapped)), 39)
        self.assertTrue(all(mapped[s] != s for s in range(39)))

    def test_five_rewording_templates_zero_form_drift(self) -> None:
        samples = [
            "What are objects to the front of the ego car?",
            "What is the traffic signal that the ego vehicle should pay attention to?",
            "Is <c4,CAM_FRONT,850.8,481.7> a traffic sign or a road barrier?",
            "Is <c2,CAM_FRONT,862.5,453.3> an object that the ego vehicle should consider in the current scene?",
            "Is it necessary for the ego vehicle to take <c5,CAM_FRONT,873.4,398.4> into account?",
        ]
        pairs, drift = verify_rewording_form_invariance(samples)
        self.assertEqual(len(pairs), 5)
        self.assertEqual(drift, 0)
        self.assertEqual(pairs[0][1], "Which objects are in front of the ego car?")
        self.assertEqual(pairs[2][1], "Is <c4,CAM_FRONT,850.8,481.7> a road barrier or a traffic sign?")
        with self.assertRaises(ValueError):
            reword_question_template("Unreviewed arbitrary question?")


class TestSpiceGuardAndCliRunners(unittest.TestCase):
    def test_spice_empty_or_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            compute_spice({"q1": "car"}, {"q2": ["car"]})
        with self.assertRaises(ValueError):
            compute_spice({}, {})

    def test_cli_run_candidates_and_reviews_mock_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            cand_out = root / "candidates.jsonl"
            rev_out = root / "reviews.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "qa_id": "scene0:frame0:perception:0",
                        "group_id": "log_demo",
                        "category": "perception",
                        "question": "What are objects to the front of the ego car?",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rc1 = cli_main(
                [
                    "run-candidates",
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(cand_out),
                    "--intervention",
                    "blank",
                    "--mock",
                ]
            )
            self.assertEqual(rc1, 0)
            cand_rows = [json.loads(line) for line in cand_out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(cand_rows), 3)
            self.assertEqual({r["model"] for r in cand_rows}, {"2B", "4B", "8B"})
            self.assertTrue(all(len(r["prompt_sha256"]) == 64 for r in cand_rows))

            rc2 = cli_main(
                [
                    "run-reviews",
                    "--manifest",
                    str(manifest),
                    "--candidates",
                    str(cand_out),
                    "--output",
                    str(rev_out),
                    "--policy",
                    "all",
                    "--mock",
                ]
            )
            self.assertEqual(rc2, 0)
            rev_rows = [json.loads(line) for line in rev_out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rev_rows), 1)
            self.assertEqual(rev_rows[0]["unique_review_calls"], 11)
            self.assertTrue(rev_rows[0]["policies"]["exchange2"]["gate_active"])


if __name__ == "__main__":
    unittest.main()
