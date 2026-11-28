"""Unit tests for Stage-1 routing F(q), m_e(q), P(), and Stage-2 lexical filters N/X."""

from __future__ import annotations

import unittest

from vlm_routing.routing.stage1 import (
    build_expert_prompt,
    classify_question_form,
    parse_binary_label,
    select_stage1_expert,
)
from vlm_routing.verification.predicates import (
    broad_gate_activated,
    existential_predicate,
    is_object_consideration_query,
    nominal_phrase_predicate,
    normalize_answer_prefix,
    selective_gate_activated,
)


class TestRoutingAndPredicates(unittest.TestCase):
    def test_stage1_classifier_and_selector(self) -> None:
        cases = [
            ("What are objects to the front of the ego car?", "open", "2B"),
            ("  Can you describe the traffic ahead?", "open", "2B"),
            ("Could you list all pedestrians nearby?", "open", "2B"),
            ("Describe the current road layout.", "open", "2B"),
            ("Is <c4,CAM_FRONT,850.8,481.7> a traffic sign or a road barrier?", "binary", "8B"),
            (
                "Is it necessary for the ego vehicle to take <c5,CAM_FRONT,873.4,398.4> into account?",
                "binary",
                "8B",
            ),
            ("Should the ego car slow down?", "binary", "8B"),
            ("Unclassified fallback prompt text.", "binary", "8B"),
        ]
        for question, expected_form, expected_expert in cases:
            with self.subTest(question=question):
                self.assertEqual(classify_question_form(question), expected_form)
                self.assertEqual(select_stage1_expert(question), expected_expert)

    def test_binary_label_parser(self) -> None:
        cases = [
            ("Yes.", "Yes"),
            ("  Answer: no, it is separated.", "No"),
            ("A: YES", "Yes"),
            ("traffic sign", None),
            ("There are many cars.", None),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(parse_binary_label(raw), expected)

    def test_context_decoupling_prompt_builder(self) -> None:
        prompt = build_expert_prompt(
            "What are objects to the front of the ego car?",
            "perception",
            debate_observations="",
        )
        self.assertIn("ANALYSIS CONTEXT:\n\n", prompt)
        self.assertIn("QUESTION TYPE: PERCEPTION", prompt)
        self.assertIn("QUESTION: What are objects to the front of the ego car?", prompt)

    def test_lexical_predicates_and_gates(self) -> None:
        self.assertEqual(
            normalize_answer_prefix("  Answer: There is a blue van."),
            "There is a blue van.",
        )
        self.assertTrue(nominal_phrase_predicate("A blue van and two motorcycles ahead."))
        self.assertFalse(nominal_phrase_predicate("There is a blue van ahead."))
        self.assertTrue(existential_predicate("Answer: There are two cars ahead."))
        self.assertFalse(existential_predicate("Two cars ahead."))

        icl_set = {"There are many cars in front of the ego car.", "Yes.", "No."}
        answers_open = {
            "2B": "There are many cars in front of the ego car.",
            "4B": "There is a blue van ahead.",
            "8B": "A blue van and a motorcycle ahead.",
        }
        self.assertTrue(
            selective_gate_activated("What are objects to the front?", answers_open, icl_set)
        )
        self.assertTrue(
            broad_gate_activated("What are objects to the front?", answers_open, icl_set)
        )

        q_consider = "Is <c2,CAM_FRONT,862.5,453.3> an object that the ego vehicle should consider?"
        self.assertTrue(is_object_consideration_query(q_consider))
        answers_bin = {"2B": "No.", "4B": "No.", "8B": "Yes."}
        self.assertTrue(broad_gate_activated(q_consider, answers_bin, icl_set))
        self.assertFalse(selective_gate_activated(q_consider, answers_bin, icl_set))
