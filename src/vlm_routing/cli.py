"""Unified CLI (`vlm-routing`) for CPU demos, S1 40-log auditing, and Table 3 router baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image

from vlm_routing.backends.base import MockBackend
from vlm_routing.baselines.routers import evaluate_all_table3_baselines
from vlm_routing.evaluation.analytics import cost_adjusted_utility
from vlm_routing.evaluation.audit_s1 import load_s1_questions_and_scores, verify_s1_archive
from vlm_routing.routing.schedules import compute_schedule_budgets
from vlm_routing.routing.stage1 import classify_question_form, select_stage1_expert
from vlm_routing.types import POLICIES, ExpertId, GenerationOutput, QueryItem
from vlm_routing.verification.anonymize import expert_to_label
from vlm_routing.verification.engine import evaluate_all_policies_shared


def _cmd_demo() -> int:
    """Zero-GPU synthetic end-to-end plumbing demo covering Stage-1 and Stage-2."""
    icl_answers = {
        "There are many cars, two trucks, one trailer, and one pedestrian in front of the ego car.",
        "There are many traffic cones, many cars, two barriers, and one truck in front of the ego car.",
        "Yes.",
        "No.",
    }
    sample = QueryItem(
        qa_id="demo_scene:frame0:perception:0",
        question="What are objects to the front of the ego car?",
        category="perception",
        direct_answers={
            "2B": "There are many cars, two trucks, one trailer, and one pedestrian in front of the ego car.",
            "4B": "There is a blue van and a motorcycle in front of the ego car.",
            "8B": "A blue van and a motorcycle ahead.",
        },
    )
    kappa_4 = expert_to_label(sample.qa_id)["4B"]

    def mock_handler(model_key: str, images: Any, prompt: str, max_new_tokens: int) -> GenerationOutput:
        if "\nROLE: JUDGE\n" in prompt:
            payload = {
                "TARGET_OBJECT": "front road users",
                "QUESTION_CONDITION": "SCENE_DESCRIPTION",
                "EVIDENCE_ASSESSMENT": "Candidate matches visible van and motorcycle.",
                "SELECTED_CANDIDATE": kappa_4,
                "REASON": "Best supported by visible scene.",
            }
        else:
            payload = {
                "TARGET_OBJECT": "front road users",
                "QUESTION_CONDITION": "SCENE_DESCRIPTION",
                "OBSERVATIONS": "Blue van and motorcycle visible.",
                "COUNTEREVIDENCE": "No trailer observed.",
                "SUPPORT": kappa_4,
                "UNCERTAINTY": "Low.",
            }
        return GenerationOutput(text=json.dumps(payload), finish_reason="eos")

    backend = MockBackend(mock_handler)
    synthetic_img = Image.new("RGB", (1600, 900), (120, 120, 120))
    results, unique_calls = evaluate_all_policies_shared(
        query=sample,
        image=synthetic_img,
        backend=backend,
        icl_answers=icl_answers,
    )
    summary = {
        "note": "Synthetic CPU demo (not real VLM inference)",
        "stage1_form": classify_question_form(sample.question),
        "stage1_expert": select_stage1_expert(sample.question),
        "unique_stage2_calls_shared": len(unique_calls),
        "policies": {
            name: {
                "gate_active": res.gate_active,
                "switched": res.switched,
                "selected_model": res.selected_model,
            }
            for name, res in results.items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_verify_s1(s1_zip: Path | None) -> int:
    report = verify_s1_archive(s1_zip)
    print(
        f"Verified S1 archive: {report.n_eval_logs} eval / {report.n_icl_logs} ICL / "
        f"{report.n_dev_logs} dev logs (50 disjoint)"
    )
    print(
        f"Accounting: {report.n_questions:,} questions | {report.n_candidate_calls:,} candidate calls | "
        f"{report.n_gate_activations} gate activations ({report.n_existential_passing} pass EX) | "
        f"{report.n_unique_review_calls:,} unique review calls"
    )
    print("\nTable 2 Policies (4-decimal display):")
    print(f"{'Policy':32s} | {'SPICE':>8s} | {'Binary':>8s} | {'ROUGE-L':>8s} | {'Sw':>4s}")
    print("-" * 72)
    order = [
        "fixed2B",
        "fixed4B",
        "fixed8B",
        "stage1",
        "fixed_demonstration_response",
        "independent1",
        "independent2",
        "exchange2",
        "single",
    ]
    for pol in order:
        m = report.policy_metrics[pol]
        print(
            f"{pol:32s} | {m['spice']:8.4f} | {m['binary_prefix']:8.4f} | "
            f"{m['rouge_l']:8.4f} | {m['replacements']:4d}"
        )

    p1 = report.proposition1_exchange2
    print(
        f"\nProposition 1 (Exchange 2, d_pi=5): full={p1.c_full:,}, lazy={p1.c_lazy:,}, "
        f"short={p1.c_short:,} (optimal={p1.short_is_optimal}), E4-first={p1.c_e4_first:,} "
        f"(saves {p1.savings_probe_order:,} probe calls, {p1.savings_lazy_to_short} review calls)"
    )
    print(
        f"Equation (5) Open SPICE (Exchange 2 vs Stage-1): "
        f"{report.exchange2_vs_stage1_open_gains} gains (W+={report.exchange2_vs_stage1_open_gain_sum:.4f}), "
        f"{report.exchange2_vs_stage1_open_losses} losses (W-={report.exchange2_vs_stage1_open_loss_sum:.4f}), "
        f"net={report.exchange2_vs_stage1_open_gain_sum - report.exchange2_vs_stage1_open_loss_sum:.4f}"
    )

    # Section 5 Proposition 2 cost-adjusted ROUGE-L utility 1,000 * v_{pi, sigma} at lambda = 0.0010
    lam = 0.0010
    n_q = report.n_questions
    print("\nProposition 2 Cost-Adjusted ROUGE-L Utility (1,000 * v_{pi,sigma}, lambda=0.0010):")
    s1_u = 1000.0 * cost_adjusted_utility(float(report.policy_metrics["stage1"]["rouge_l"]), 1.0, lam)
    print(f"  Stage-1      : {s1_u:.4f}")
    for pol in ("independent1", "independent2", "single", "exchange2"):
        b = compute_schedule_budgets(
            n_total=14650,
            n_icl=2916,
            n_selective=159,
            n_existential=150,
            n_ex_distinct=2746,
            review_calls_per_item=POLICIES[pol].review_calls,
        )
        u_short = 1000.0 * cost_adjusted_utility(
            float(report.policy_metrics[pol]["rouge_l"]), b.c_short / n_q, lam
        )
        u_full = 1000.0 * cost_adjusted_utility(
            float(report.policy_metrics[pol]["rouge_l"]), b.c_full / n_q, lam
        )
        print(f"  {pol:12s} : short={u_short:.4f} | full={u_full:.4f}")
    return 0


def _cmd_compare_routers(s1_zip: Path | None, draws: int) -> int:
    questions, by_policy = load_s1_questions_and_scores(s1_zip)
    expert_scores: dict[ExpertId, dict[str, dict[str, Any]]] = {
        "2B": by_policy["fixed2B"],
        "4B": by_policy["fixed4B"],
        "8B": by_policy["fixed8B"],
    }
    reports = evaluate_all_table3_baselines(
        questions, expert_scores, by_policy["stage1"], bootstrap_draws=draws
    )
    print("Table 3 Question-Only Router Baselines (14,650 QA, 5-fold physical-log-disjoint CV):")
    print(f"{'Routing policy':42s} | {'SPICE':>8s} | {'Binary':>8s} | {'ROUGE-L':>8s} | Assignments")
    print("-" * 105)
    for rep in reports:
        print(
            f"{rep.name:42s} | {rep.spice:8.4f} | {rep.binary_prefix:8.4f} | "
            f"{rep.rouge_l:8.4f} | {rep.assignments}"
        )
        if rep.stage1_minus_policy is not None:
            bp = rep.stage1_minus_policy["yes_no_prefix_accuracy"]
            rl = rep.stage1_minus_policy["rouge_l"]
            print(
                f"   Stage-1 minus Ridge: Binary +{bp['diff']:.4f} "
                f"[{bp['ci95'][0]:.4f}, {bp['ci95'][1]:.4f}] | "
                f"ROUGE-L +{rl['diff']:.4f} [{rl['ci95'][0]:.4f}, {rl['ci95'][1]:.4f}]"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vlm-routing",
        description="Expert Routing and Selective Verification CLI (offline audit, baselines, CPU demo).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run zero-GPU synthetic Stage-1 + Stage-2 plumbing demo.")

    p_s1 = sub.add_parser("verify-s1", help="Verify all 40-log Table 2/4/5 and Prop. 1/2 claims from S1.")
    p_s1.add_argument("--s1-zip", type=Path, default=None, help="Path to Supplementary_File_S1.zip")

    p_rt = sub.add_parser("compare-routers", help="Reproduce Table 3 question-only router baselines from S1.")
    p_rt.add_argument("--s1-zip", type=Path, default=None, help="Path to Supplementary_File_S1.zip")
    p_rt.add_argument("--draws", type=int, default=10000, help="Bootstrap resamples (default: 10000)")

    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo()
    if args.command == "verify-s1":
        return _cmd_verify_s1(args.s1_zip)
    if args.command == "compare-routers":
        return _cmd_compare_routers(args.s1_zip, args.draws)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
