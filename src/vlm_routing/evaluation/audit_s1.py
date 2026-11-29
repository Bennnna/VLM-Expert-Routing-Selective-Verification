"""Offline independent auditor for Supplementary File S1 (40 logs, 14,650 questions)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from vlm_routing.routing.schedules import ScheduleBudgets, compute_schedule_budgets
from vlm_routing.routing.stage1 import build_expert_prompt, classify_question_form
from vlm_routing.types import POLICIES

_DEFAULT_S1_ZIP = Path(__file__).resolve().parents[3] / "artifacts/Supplementary_File_S1.zip"


@dataclass(frozen=True)
class S1AuditReport:
    """Verified accounting, Table 2 metrics, and Proposition 1 budgets from S1."""

    n_eval_logs: int
    n_icl_logs: int
    n_dev_logs: int
    n_questions: int
    n_candidate_calls: int
    n_gate_activations: int
    n_existential_passing: int
    n_unique_review_calls: int
    policy_metrics: dict[str, dict[str, float | int]]
    proposition1_exchange2: ScheduleBudgets
    exchange2_vs_stage1_open_gain_sum: float
    exchange2_vs_stage1_open_loss_sum: float
    exchange2_vs_stage1_open_gains: int
    exchange2_vs_stage1_open_losses: int


def _read_zip_json(zf: zipfile.ZipFile, member: str) -> Any:
    return json.loads(zf.read(member).decode("utf-8"))


def _iter_zip_jsonl(zf: zipfile.ZipFile, member: str) -> list[dict[str, Any]]:
    raw = zf.read(member).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def load_s1_questions_and_scores(
    s1_zip_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    """Load questions and per-policy item scores directly from ``Supplementary_File_S1.zip``."""
    path = s1_zip_path or _DEFAULT_S1_ZIP
    with zipfile.ZipFile(path) as zf:
        questions = {r["qa_id"]: r for r in _iter_zip_jsonl(zf, "S1/questions.jsonl")}
        by_policy: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in _iter_zip_jsonl(zf, "S1/item_scores.jsonl"):
            by_policy[row["policy"]][row["qa_id"]] = row
    return questions, dict(by_policy)


def load_s1_development_12qa(
    s1_zip_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, float]]]]:
    """Load the 12 disjoint development questions (4 logs) and per-expert ROUGE-L scores from S1."""
    path = s1_zip_path or _DEFAULT_S1_ZIP
    with zipfile.ZipFile(path) as zf:
        splits = _read_zip_json(zf, "S1/physical_log_splits.json")
        dev_rows = _iter_zip_jsonl(zf, "S1/development_router_12qa.jsonl")
        if len(dev_rows) != 12:
            raise AssertionError(f"Expected 12 development questions in S1, got {len(dev_rows)}.")
        if {r["group_id"] for r in dev_rows} != set(splits["development"]):
            raise AssertionError("Development question log IDs do not match splits['development'].")
        dev_questions = {
            r["qa_id"]: {
                "qa_id": r["qa_id"],
                "group_id": r["group_id"],
                "category": r["category"],
                "question": r["question"],
            }
            for r in dev_rows
        }
        dev_expert_scores: dict[str, dict[str, dict[str, float]]] = {
            m: {r["qa_id"]: {"rouge_l": float(r["rouge_l"][m])} for r in dev_rows}
            for m in ("2B", "4B", "8B")
        }
    return dev_questions, dev_expert_scores


def verify_s1_archive(s1_zip_path: Path | None = None) -> S1AuditReport:
    """Independently verify every claim in Tables 1, 2, 4, 5 and Proposition 1 from S1."""
    path = s1_zip_path or _DEFAULT_S1_ZIP
    with zipfile.ZipFile(path) as zf:
        splits = _read_zip_json(zf, "S1/physical_log_splits.json")
        n_eval, n_icl, n_dev = (
            len(set(splits["evaluation"])),
            len(set(splits["ICL"])),
            len(set(splits["development"])),
        )
        if (n_eval, n_icl, n_dev) != (40, 6, 4):
            raise AssertionError(f"Expected (40, 6, 4) disjoint logs, got {(n_eval, n_icl, n_dev)}.")
        if len(set.union(*(set(v) for v in splits.values()))) != 50:
            raise AssertionError("Physical log splits are not mutually disjoint.")

        questions = {r["qa_id"]: r for r in _iter_zip_jsonl(zf, "S1/questions.jsonl")}
        if len(questions) != 14650:
            raise AssertionError(f"Expected 14,650 questions, found {len(questions)}.")
        if {q["group_id"] for q in questions.values()} != set(splits["evaluation"]):
            raise AssertionError("Question log IDs do not match the 40 evaluation logs.")

        # Verify zero-call question-form classifier F(q) on all 14,650 questions
        for q in questions.values():
            form = classify_question_form(q["question"])
            expected_form = "open" if q["input_form"] == "open" else "binary"
            if form != expected_form:
                raise AssertionError(f"F(q) mismatch on {q['qa_id']}: {form} != {expected_form}")

        # Verify all 43,950 candidate prompt SHA-256 hashes against expert_prompt.txt
        tpl = zf.read("S1/expert_prompt.txt").decode("utf-8")
        seen_candidates: set[tuple[str, str]] = set()
        for row in _iter_zip_jsonl(zf, "S1/candidate_calls.jsonl"):
            q = questions[row["qa_id"]]
            filled = build_expert_prompt(q["question"], q["category"], "", template=tpl)
            digest = hashlib.sha256(filled.encode("utf-8")).hexdigest()
            if digest != row["prompt_sha256"]:
                raise AssertionError(f"Prompt SHA-256 mismatch on {row['qa_id']} ({row['model']}).")
            key = (row["qa_id"], row["model"])
            if key in seen_candidates:
                raise AssertionError(f"Duplicate candidate call key {key}.")
            seen_candidates.add(key)
        if len(seen_candidates) != 43950:
            raise AssertionError(f"Expected 43,950 candidate calls, got {len(seen_candidates)}.")

        # Verify gate decisions and all 1,749 unique review calls
        gates = {r["qa_id"]: r for r in _iter_zip_jsonl(zf, "S1/gate_decisions.jsonl")}
        if set(gates.keys()) != set(questions.keys()):
            raise AssertionError("Gate decisions keys do not match questions.")
        active_ids = {qid for qid, g in gates.items() if g["trigger"]}
        existential_active = {qid for qid in active_ids if gates[qid]["existential4B"]}
        if len(active_ids) != 159 or len(existential_active) != 150:
            raise AssertionError(
                f"Expected 159 active and 150 existential-passing items, got "
                f"{len(active_ids)} and {len(existential_active)}."
            )

        review_templates = _read_zip_json(zf, "S1/review_prompt_templates.json")
        seen_reviews: set[tuple[str, str]] = set()
        for row in _iter_zip_jsonl(zf, "S1/review_calls.jsonl"):
            key = (row["qa_id"], row["call_id"])
            if key in seen_reviews or row["qa_id"] not in active_ids:
                raise AssertionError(f"Invalid or duplicate review call {key}.")
            seen_reviews.add(key)
            _, payload = row["prompt"].split("\nINPUT:\n", 1)
            if review_templates[row["role"]].replace("{input_json}", payload) != row["prompt"]:
                raise AssertionError(f"Review prompt template mismatch on {key}.")
        if len(seen_reviews) != 1749:
            raise AssertionError(f"Expected 1,749 unique review calls, got {len(seen_reviews)}.")

        # Aggregate all 9 Table 2 policies
        by_policy: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in _iter_zip_jsonl(zf, "S1/item_scores.jsonl"):
            if row["qa_id"] in by_policy[row["policy"]]:
                raise AssertionError(f"Duplicate score entry for {row['policy']}:{row['qa_id']}.")
            by_policy[row["policy"]][row["qa_id"]] = row

        if len(by_policy) != 9:
            raise AssertionError(f"Expected 9 policies in S1, found {len(by_policy)}.")

        policy_metrics: dict[str, dict[str, float | int]] = {}
        gated_names = set(POLICIES.keys())
        for pol, records in by_policy.items():
            if set(records.keys()) != set(questions.keys()):
                raise AssertionError(f"Policy {pol} missing questions.")
            spices = [r["spice"] for r in records.values() if r["spice"] is not None]
            bins = [
                r["yes_no_prefix_accuracy"]
                for r in records.values()
                if r["yes_no_prefix_accuracy"] is not None
            ]
            rouges = [r["rouge_l"] for r in records.values() if r["rouge_l"] is not None]
            if (len(spices), len(bins), len(rouges)) != (2922, 11728, 14650):
                raise AssertionError(f"Unexpected denominators for {pol}.")
            switches = (
                sum(1 for g in gates.values() if g["policies"][pol]["switch"])
                if pol in gated_names
                else 0
            )
            policy_metrics[pol] = {
                "spice": mean(spices),
                "binary_prefix": mean(bins),
                "rouge_l": mean(rouges),
                "replacements": switches,
            }

        # Exact gain-loss decomposition for Exchange 2 vs Stage-1 (Section 5)
        s1_rec = by_policy["stage1"]
        ex2_rec = by_policy["exchange2"]
        open_deltas = [
            float(ex2_rec[qid]["spice"]) - float(s1_rec[qid]["spice"])
            for qid in questions
            if s1_rec[qid]["spice"] is not None
        ]
        gains = [d for d in open_deltas if d > 1e-12]
        losses = [-d for d in open_deltas if d < -1e-12]

        n_icl_derived = sum(
            1
            for qid, q in questions.items()
            if q["input_form"] == "open" and bool(gates[qid]["icl_match_2B"])
        )
        n_ex_distinct_derived = sum(
            1
            for qid, q in questions.items()
            if q["input_form"] == "open"
            and bool(gates[qid]["icl_match_2B"])
            and bool(gates[qid]["existential4B"])
            and bool(gates[qid]["distinct_4B_vs_2B"])
        )
        n_a_ex_distinct_derived = sum(
            1 for qid in existential_active if bool(gates[qid]["distinct_4B_vs_2B"])
        )

        prop1_ex2 = compute_schedule_budgets(
            n_total=len(questions),
            n_icl=n_icl_derived,
            n_selective=len(active_ids),
            n_existential=len(existential_active),
            n_ex_distinct=n_ex_distinct_derived,
            review_calls_per_item=POLICIES["exchange2"].review_calls,
            n_a_ex_distinct=n_a_ex_distinct_derived,
        )

    return S1AuditReport(
        n_eval_logs=n_eval,
        n_icl_logs=n_icl,
        n_dev_logs=n_dev,
        n_questions=len(questions),
        n_candidate_calls=len(seen_candidates),
        n_gate_activations=len(active_ids),
        n_existential_passing=len(existential_active),
        n_unique_review_calls=len(seen_reviews),
        policy_metrics=policy_metrics,
        proposition1_exchange2=prop1_ex2,
        exchange2_vs_stage1_open_gain_sum=sum(gains),
        exchange2_vs_stage1_open_loss_sum=sum(losses),
        exchange2_vs_stage1_open_gains=len(gains),
        exchange2_vs_stage1_open_losses=len(losses),
    )
