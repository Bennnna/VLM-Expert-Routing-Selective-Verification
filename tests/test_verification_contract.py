"""Unit tests for Stage-2 anonymization, 256x256 patch cropping, contract parser, and Rev_pi."""

from __future__ import annotations

import hashlib
import json
import unittest

from PIL import Image

from vlm_routing.backends.base import MockBackend
from vlm_routing.types import POLICIES, GenerationOutput, QueryItem
from vlm_routing.verification.anonymize import (
    anonymized_label_map,
    build_eligible_candidates,
    expert_to_label,
)
from vlm_routing.verification.contract import parse_review_response
from vlm_routing.verification.engine import evaluate_all_policies_shared, execute_review_policy
from vlm_routing.verification.patch import crop_question_patch, parse_coordinate_tag


class TestVerificationContract(unittest.TestCase):
    def test_sha256_anonymization_and_pre_filtering_stability(self) -> None:
        qa_id = "00590cbfa24a430a8c274b51e1c71231:0dd2b3a691554932abed501d3b33310e:planning:0"
        expected_order = sorted(
            ("8B", "4B", "2B"),
            key=lambda m: hashlib.sha256(f"{qa_id}|{m}".encode()).hexdigest(),
        )
        mapping = anonymized_label_map(qa_id)
        self.assertEqual([mapping["A"], mapping["B"], mapping["C"]], expected_order)

        eligible = build_eligible_candidates(
            qa_id,
            "Is <c1,CAM_FRONT,100.0,100.0> a traffic sign or a road barrier?",
            {"2B": "No.", "4B": "traffic sign", "8B": "Yes."},
        )
        self.assertEqual(len(eligible), 2)
        inv = expert_to_label(qa_id)
        self.assertEqual({entry["candidate"] for entry in eligible}, {inv["2B"], inv["8B"]})

    def test_256x256_patch_crop_with_edge_black_padding(self) -> None:
        img = Image.new("RGB", (1600, 900), (200, 150, 100))
        q_edge = "Is <c1,CAM_FRONT,10.4,5.6> an object that the ego vehicle should consider?"
        coord = parse_coordinate_tag(q_edge)
        self.assertIsNotNone(coord)
        assert coord is not None
        self.assertEqual(coord.tag, "c1")
        patch, geo = crop_question_patch(img, q_edge)
        self.assertIsNotNone(patch)
        assert patch is not None
        self.assertEqual(patch.size, (256, 256))
        self.assertTrue(geo["patch_provided"])
        self.assertEqual(geo["window_original"], [-118, -122, 138, 134])
        self.assertEqual(patch.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(patch.getpixel((128, 128)), (200, 150, 100))

        patch_none, geo_none = crop_question_patch(
            img, "What are objects to the front of the ego car?"
        )
        self.assertIsNone(patch_none)
        self.assertFalse(geo_none["patch_provided"])

    def test_strict_contract_parser_rejects_malformed_and_truncated(self) -> None:
        good_actor = json.dumps(
            {
                "TARGET_OBJECT": "front vehicles",
                "QUESTION_CONDITION": "SCENE_DESCRIPTION",
                "OBSERVATIONS": "Blue van supported.",
                "COUNTEREVIDENCE": "No trailer visible.",
                "SUPPORT": "B",
                "UNCERTAINTY": "Low.",
            }
        )
        ok = parse_review_response(good_actor, "SCENE_DESCRIPTION", ("A", "B", "C"), "A")
        self.assertEqual(ok.status, "parsed")
        self.assertEqual(ok.selection, "B")

        trunc = parse_review_response(
            good_actor, "SCENE_DESCRIPTION", ("A", "B", "C"), "A", finish_reason="length_or_other"
        )
        self.assertEqual(trunc.status, "contract_failure")
        self.assertEqual(trunc.selection, "ABSTAIN")

        bad_sel = parse_review_response(good_actor, "SCENE_DESCRIPTION", ("A", "C"), "A")
        self.assertEqual(bad_sel.status, "contract_failure")
        self.assertEqual(bad_sel.selection, "ABSTAIN")

    def test_review_policies_call_counts_and_shared_11_call_union(self) -> None:
        icl_set = {"There are many cars in front of the ego car."}
        query = QueryItem(
            qa_id="scene0:frame0:perception:1",
            question="What are objects to the front of the ego car?",
            category="perception",
            direct_answers={
                "2B": "There are many cars in front of the ego car.",
                "4B": "There is a blue van ahead.",
                "8B": "A blue van ahead.",
            },
        )
        kappa_4 = expert_to_label(query.qa_id)["4B"]

        def handler(
            model_key: str, images: object, prompt: str, max_new_tokens: int
        ) -> GenerationOutput:
            if "\nROLE: JUDGE\n" in prompt:
                obj = {
                    "TARGET_OBJECT": "front vehicles",
                    "QUESTION_CONDITION": "SCENE_DESCRIPTION",
                    "EVIDENCE_ASSESSMENT": "Consistent.",
                    "SELECTED_CANDIDATE": kappa_4,
                    "REASON": "Supported.",
                }
            else:
                obj = {
                    "TARGET_OBJECT": "front vehicles",
                    "QUESTION_CONDITION": "SCENE_DESCRIPTION",
                    "OBSERVATIONS": "Blue van visible.",
                    "COUNTEREVIDENCE": "None.",
                    "SUPPORT": kappa_4,
                    "UNCERTAINTY": "Low.",
                }
            return GenerationOutput(text=json.dumps(obj), finish_reason="eos")

        img = Image.new("RGB", (1600, 900), (100, 100, 100))
        for spec in POLICIES.values():
            backend = MockBackend(handler)
            res = execute_review_policy(
                query=query, image=img, backend=backend, policy=spec, icl_answers=icl_set
            )
            self.assertTrue(res.gate_active)
            self.assertTrue(res.switched)
            self.assertEqual(res.selected_model, "4B")
            self.assertEqual(len(res.calls), spec.review_calls)
            self.assertEqual(len(backend.call_log), spec.review_calls)

        shared_backend = MockBackend(handler)
        all_res, unique_calls = evaluate_all_policies_shared(
            query=query, image=img, backend=shared_backend, icl_answers=icl_set
        )
        self.assertEqual(len(unique_calls), 11)
        self.assertEqual(len(shared_backend.call_log), 11)
        self.assertTrue(all(r.switched and r.selected_model == "4B" for r in all_res.values()))
