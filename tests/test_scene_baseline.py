"""Unit tests for Scene-level JSONv4 parsers and m_s = bot termination rule (Section 4.5.1)."""

from __future__ import annotations

import json
import unittest

from PIL import Image

from vlm_routing.backends.base import MockBackend
from vlm_routing.scene_baseline.protocol import (
    level_to_expert,
    parse_assessment_field,
    parse_final_judgment,
    parse_sufficiency_json,
)
from vlm_routing.scene_baseline.runner import SceneRoutingError, run_scene_level_debate
from vlm_routing.types import GenerationOutput, QueryItem


class TestSceneBaseline(unittest.TestCase):
    def test_jsonv4_parsers_and_bijection(self) -> None:
        lvl, diag = parse_assessment_field("Safety: [HIGH]\nComplexity: MEDIUM\n", "Safety")
        self.assertEqual(lvl, "HIGH")
        self.assertEqual(diag["code"], "explicit_bracketed_assessment_field")

        lvl_bad, _ = parse_assessment_field("Safety: HIGH\nSafety: LOW\n", "Safety")
        self.assertIsNone(lvl_bad)

        dec, sdiag = parse_sufficiency_json(
            '{"decision":"SUFFICIENT","basis_code":"DECISION_SUPPORTED"}'
        )
        self.assertEqual(dec, "SUFFICIENT")
        self.assertEqual(sdiag["status"], "valid")

        elvl, fdiag = parse_final_judgment(
            '{"final_safety":"MEDIUM","final_complexity":"HIGH","expert_level":"HIGH"}'
        )
        self.assertEqual(elvl, "HIGH")
        self.assertEqual(level_to_expert(elvl), "8B")
        self.assertEqual(fdiag["status"], "valid")
        self.assertIsNone(level_to_expert(None))

    def test_invalid_final_selection_terminates_without_expert_call(self) -> None:
        bad_cases = [
            ("not json", "eos"),
            ('{"final_safety":"LOW","final_complexity":"LOW"}', "eos"),
            ('{"final_safety":"LOW","final_complexity":"LOW","expert_level":"ULTRA"}', "eos"),
            (
                '{"final_safety":"LOW","final_complexity":"LOW","expert_level":"LOW","extra":"x"}',
                "eos",
            ),
            ('{"final_safety":"LOW","final_complexity":"LOW","expert_level":"LOW"}', "length_or_other"),
        ]
        questions = [
            QueryItem(qa_id="q1", question="What are objects ahead?", category="perception"),
            QueryItem(qa_id="q2", question="Is <c1,CAM_FRONT,10,10> a sign?", category="prediction"),
            QueryItem(
                qa_id="q3", question="Should ego consider <c2,CAM_FRONT,20,20>?", category="planning"
            ),
        ]
        img = Image.new("RGB", (640, 360), (50, 50, 50))

        for bad_final_text, finish in bad_cases:
            with self.subTest(bad_final_text=bad_final_text, finish=finish):

                def bad_handler(
                    model_key: str,
                    images: object,
                    prompt: str,
                    max_new_tokens: int,
                    _txt: str = bad_final_text,
                    _fin: str = finish,
                ) -> GenerationOutput:
                    if "expert_level" in prompt:
                        return GenerationOutput(text=_txt, finish_reason=_fin)
                    if "basis_code" in prompt:
                        return GenerationOutput(
                            text='{"decision":"SUFFICIENT","basis_code":"DECISION_SUPPORTED"}',
                            finish_reason="eos",
                        )
                    return GenerationOutput(text="Safety: MEDIUM\nComplexity: MEDIUM\n", finish_reason="eos")

                backend = MockBackend(bad_handler)
                with self.assertRaises(SceneRoutingError):
                    run_scene_level_debate(image=img, questions=questions, backend=backend, rounds=3)
                self.assertEqual(len(backend.call_log), 16)

    def test_valid_scene_level_run_completes_5tau_plus_1_plus_n_calls(self) -> None:
        questions = [
            QueryItem(qa_id="q1", question="What are objects ahead?", category="perception"),
            QueryItem(qa_id="q2", question="Is <c1,CAM_FRONT,10,10> a sign?", category="prediction"),
            QueryItem(
                qa_id="q3", question="Should ego consider <c2,CAM_FRONT,20,20>?", category="planning"
            ),
        ]
        img = Image.new("RGB", (640, 360), (50, 50, 50))

        def good_handler(
            model_key: str, images: object, prompt: str, max_new_tokens: int
        ) -> GenerationOutput:
            if "expert_level" in prompt:
                return GenerationOutput(
                    text=json.dumps(
                        {
                            "final_safety": "MEDIUM",
                            "final_complexity": "MEDIUM",
                            "expert_level": "MEDIUM",
                        }
                    ),
                    finish_reason="eos",
                )
            if "basis_code" in prompt:
                return GenerationOutput(
                    text='{"decision":"SUFFICIENT","basis_code":"DECISION_SUPPORTED"}',
                    finish_reason="eos",
                )
            return GenerationOutput(text="Safety: MEDIUM\nComplexity: MEDIUM\n", finish_reason="eos")

        backend = MockBackend(good_handler)
        res = run_scene_level_debate(image=img, questions=questions, backend=backend, rounds=3)
        self.assertEqual(res.selected_expert, "4B")
        self.assertEqual(res.total_calls, 19)
        self.assertEqual(len(res.history), 3)
        self.assertEqual(res.history[0].sufficiency_diagnostic["status"], "valid")
        self.assertEqual(set(res.answers.keys()), {"q1", "q2", "q3"})
