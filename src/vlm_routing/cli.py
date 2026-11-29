"""Unified CLI (`vlm-routing`) for CPU demos, S1 40-log auditing, Table 3 baselines, and manifest runners."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image

from vlm_routing.backends.base import MockBackend, VLMBackend
from vlm_routing.backends.huggingface import HuggingFaceVLMBackend, bind_gpu_uuid
from vlm_routing.baselines.routers import evaluate_all_table3_baselines
from vlm_routing.evaluation.analytics import cost_adjusted_utility
from vlm_routing.evaluation.audit_s1 import (
    load_s1_development_12qa,
    load_s1_questions_and_scores,
    verify_s1_archive,
)
from vlm_routing.evaluation.interventions import (
    ImageInterventionMode,
    apply_image_intervention,
    reword_question_template,
    shuffled_scene_index,
)
from vlm_routing.routing.schedules import compute_schedule_budgets
from vlm_routing.routing.stage1 import (
    build_expert_prompt,
    classify_question_form,
    select_stage1_expert,
)
from vlm_routing.types import EXPERT_POOL, POLICIES, ExpertId, GenerationOutput, QueryItem
from vlm_routing.verification.anonymize import expert_to_label
from vlm_routing.verification.engine import evaluate_all_policies_shared, execute_review_policy

_DEFAULT_EXPERT_PROMPT = Path(__file__).resolve().parents[2] / "configs/prompts/expert_prompt.txt"
_EXPERT_MAX_TOKENS = 256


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
    k_4 = expert_to_label(sample.qa_id)["4B"]

    def mock_handler(model_key: str, images: Any, prompt: str, max_new_tokens: int) -> GenerationOutput:
        if "\nROLE: JUDGE\n" in prompt:
            payload = {
                "TARGET_OBJECT": "front road users",
                "QUESTION_CONDITION": "SCENE_DESCRIPTION",
                "EVIDENCE_ASSESSMENT": "Candidate matches visible van and motorcycle.",
                "SELECTED_CANDIDATE": k_4,
                "REASON": "Best supported by visible scene.",
            }
        else:
            payload = {
                "TARGET_OBJECT": "front road users",
                "QUESTION_CONDITION": "SCENE_DESCRIPTION",
                "OBSERVATIONS": "Blue van and motorcycle visible.",
                "COUNTEREVIDENCE": "No trailer observed.",
                "SUPPORT": k_4,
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
        f"{report.n_gate_activations} gate activations ({report.n_existential_passing} pass X) | "
        f"{report.n_unique_review_calls:,} unique review calls"
    )
    print("\nTable 2 Policies (4-decimal display):")
    print(f"{'Policy':32s} | {'Open SPICE':>10s} | {'Binary':>8s} | {'ROUGE-L':>8s} | {'Sw':>4s}")
    print("-" * 74)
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
            f"{pol:32s} | {m['spice']:10.4f} | {m['binary_prefix']:8.4f} | "
            f"{m['rouge_l']:8.4f} | {m['replacements']:4d}"
        )

    p1 = report.proposition1_exchange2
    print(
        f"\nProposition 1 derived counts: n={p1.n_total:,}, n_c={p1.n_icl:,}, "
        f"n_e={p1.n_ex_distinct:,}, |A_s|={p1.n_selective}, |A_e|={p1.n_existential}, "
        f"|A_d|={p1.n_a_ex_distinct}"
    )
    print(
        f"Proposition 1 (Exchange 2, d_p=5): d_t(w_f)={p1.d_full:,}, d_t(w_l)={p1.d_lazy:,}, "
        f"d_t(w_s)={p1.d_short:,} (optimal={p1.short_is_optimal}), E4-first={p1.d_e4_first:,} "
        f"(saves {p1.savings_probe_order:,} probe calls, {p1.savings_lazy_to_short} review calls)"
    )
    print(
        f"Equation (3) Open SPICE (Exchange 2 vs Stage-1): "
        f"{report.exchange2_vs_stage1_open_gains} gains (s_+={report.exchange2_vs_stage1_open_gain_sum:.4f}), "
        f"{report.exchange2_vs_stage1_open_losses} losses (s_-={report.exchange2_vs_stage1_open_loss_sum:.4f}), "
        f"net={report.exchange2_vs_stage1_open_gain_sum - report.exchange2_vs_stage1_open_loss_sum:.4f}"
    )

    # Section 5 Proposition 2 cost-adjusted ROUGE-L utility 1,000 * v(p, w) at lambda = 0.0010
    lam = 0.0010
    n_q = report.n_questions
    print("\nProposition 2 Cost-Adjusted ROUGE-L Utility (1,000 * v(p, w), lambda=0.0010):")
    s1_u = 1000.0 * cost_adjusted_utility(float(report.policy_metrics["stage1"]["rouge_l"]), 1.0, lam)
    print(f"  Stage-1      : {s1_u:.4f}")
    for pol in ("independent1", "independent2", "single", "exchange2"):
        b = compute_schedule_budgets(
            n_total=p1.n_total,
            n_icl=p1.n_icl,
            n_selective=p1.n_selective,
            n_existential=p1.n_existential,
            n_ex_distinct=p1.n_ex_distinct,
            review_calls_per_item=POLICIES[pol].review_calls,
            n_a_ex_distinct=p1.n_a_ex_distinct,
        )
        u_short = 1000.0 * cost_adjusted_utility(
            float(report.policy_metrics[pol]["rouge_l"]), b.d_short / n_q, lam
        )
        u_full = 1000.0 * cost_adjusted_utility(
            float(report.policy_metrics[pol]["rouge_l"]), b.d_full / n_q, lam
        )
        print(f"  {pol:12s} : short={u_short:.4f} | full={u_full:.4f}")
    return 0


def _cmd_compare_routers(s1_zip: Path | None, draws: int) -> int:
    questions, by_policy = load_s1_questions_and_scores(s1_zip)
    dev_questions, dev_expert_scores = load_s1_development_12qa(s1_zip)
    expert_scores: dict[ExpertId, dict[str, dict[str, Any]]] = {
        "2B": by_policy["fixed2B"],
        "4B": by_policy["fixed4B"],
        "8B": by_policy["fixed8B"],
    }
    reports = evaluate_all_table3_baselines(
        questions,
        expert_scores,
        by_policy["stage1"],
        dev_questions=dev_questions,
        dev_expert_scores=dev_expert_scores,
        bootstrap_draws=draws,
    )
    print("Table 3 Question-Only Router Baselines (14,650 questions, 5-fold physical-log-disjoint CV):")
    print(f"{'Routing policy':42s} | {'Open SPICE':>10s} | {'Binary':>8s} | {'ROUGE-L':>8s} | Assignments")
    print("-" * 107)
    for rep in reports:
        print(
            f"{rep.name:42s} | {rep.spice:10.4f} | {rep.binary_prefix:8.4f} | "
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


def _load_default_icl_answers(prompt_path: Path | None = None) -> set[str]:
    """Extract verbatim demonstration answers A_ICL from the 6-shot expert prompt template."""
    text = (prompt_path or _DEFAULT_EXPERT_PROMPT).read_text(encoding="utf-8")
    answers: set[str] = set()
    for line in text.splitlines():
        if line.startswith("A: "):
            ans = line[3:].strip()
            if ans:
                answers.add(ans)
    return answers


def _load_image_verified(image_path: str | None, expected_sha256: str | None, *, allow_synthetic: bool) -> Image.Image:
    if not image_path:
        if allow_synthetic:
            return Image.new("RGB", (1600, 900), (120, 120, 120))
        raise ValueError("Manifest row missing image_path (use --mock for synthetic CPU dry-runs).")
    path = Path(image_path)
    raw = path.read_bytes()
    if expected_sha256:
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"Image SHA-256 mismatch for {path}: {digest} != {expected_sha256}")
    with Image.open(path) as img:
        return img.convert("RGB")


def _cmd_run_candidates(
    *,
    manifest: Path,
    output: Path,
    models: list[ExpertId],
    cache_dir: Path | None,
    gpu_uuid: str | None,
    intervention: ImageInterventionMode,
    reword: bool,
    mock: bool,
) -> int:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty manifest: {manifest}")

    backend: VLMBackend
    if mock:
        icl_list = sorted(_load_default_icl_answers())
        icl_open = next((a for a in icl_list if len(a) > 10), "Yes.")

        def _mock_candidate(model_key: str, images: Any, prompt: str, max_new_tokens: int) -> GenerationOutput:
            if model_key == "2B":
                text = icl_open
            elif model_key == "4B":
                text = "There is a blue van and a motorcycle in front of the ego car."
            else:
                text = "Yes."
            return GenerationOutput(text=text, finish_reason="eos", input_tokens=64, output_tokens=16)

        backend = MockBackend(_mock_candidate)
    else:
        if cache_dir is None:
            raise ValueError("--cache-dir is required for GPU inference (or pass --mock).")
        bind_gpu_uuid(gpu_uuid)
        backend = HuggingFaceVLMBackend(models, cache_dir=cache_dir)

    base_images = [
        _load_image_verified(r.get("image_path"), r.get("image_sha256"), allow_synthetic=mock)
        for r in rows
    ]
    n_rows = len(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(rows):
            question = reword_question_template(row["question"]) if reword else row["question"]
            shuffled_img = None
            if intervention == "shuffled":
                offset = 19 if n_rows != 19 else 1
                shuffled_img = base_images[shuffled_scene_index(idx, n_rows, offset=offset)]
            img = apply_image_intervention(base_images[idx], intervention, shuffled_image=shuffled_img)
            prompt = build_expert_prompt(question, row["category"], "")
            prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            for model in models:
                gen = backend.generate(model, [img], prompt, max_new_tokens=_EXPERT_MAX_TOKENS)
                record = {
                    "qa_id": row["qa_id"],
                    "group_id": row.get("group_id", ""),
                    "model": model,
                    "input_form": classify_question_form(question),
                    "stage1_expert": select_stage1_expert(question),
                    "intervention": intervention,
                    "reworded": reword,
                    "prompt_sha256": prompt_sha,
                    "prediction": gen.text,
                    "finish_reason": gen.finish_reason,
                    "input_tokens": gen.input_tokens,
                    "output_tokens": gen.output_tokens,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

    print(f"Wrote {written} clean candidate records to {output}")
    return 0


def _cmd_run_reviews(
    *,
    manifest: Path,
    candidates: Path | None,
    output: Path,
    policy_name: str,
    mode: str,
    short_circuit: bool,
    cache_dir: Path | None,
    gpu_uuid: str | None,
    mock: bool,
) -> int:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    cand_map: dict[str, dict[ExpertId, str]] = {}
    if candidates is not None:
        for line in candidates.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            cand_map.setdefault(rec["qa_id"], {})[rec["model"]] = rec["prediction"]

    icl_answers = _load_default_icl_answers()
    backend: VLMBackend
    if mock:
        def _mock_review(model_key: str, images: Any, prompt: str, max_new_tokens: int) -> GenerationOutput:
            # Parse anonymized candidate labels from INPUT JSON to pick first eligible label cleanly
            _, raw_json = prompt.split("\nINPUT:\n", 1)
            payload_in = json.loads(raw_json)
            first_label = payload_in["candidate_answers_unverified"][0]["candidate"]
            cond = payload_in["question_condition"]
            if "\nROLE: JUDGE\n" in prompt:
                body = {
                    "TARGET_OBJECT": "front road users",
                    "QUESTION_CONDITION": cond,
                    "EVIDENCE_ASSESSMENT": "Consistent with visual evidence.",
                    "SELECTED_CANDIDATE": first_label,
                    "REASON": "Synthetic mock verdict.",
                }
            else:
                body = {
                    "TARGET_OBJECT": "front road users",
                    "QUESTION_CONDITION": cond,
                    "OBSERVATIONS": "Visible objects in front frame.",
                    "COUNTEREVIDENCE": "None observed.",
                    "SUPPORT": first_label,
                    "UNCERTAINTY": "Low.",
                }
            return GenerationOutput(text=json.dumps(body), finish_reason="eos")

        backend = MockBackend(_mock_review)
    else:
        if cache_dir is None:
            raise ValueError("--cache-dir is required for GPU inference (or pass --mock).")
        bind_gpu_uuid(gpu_uuid)
        backend = HuggingFaceVLMBackend(["8B"], cache_dir=cache_dir)

    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", encoding="utf-8") as fh:
        for row in rows:
            direct = cand_map.get(row["qa_id"]) or row.get("direct_answers") or {}
            missing = [m for m in EXPERT_POOL if m not in direct]
            if missing:
                raise ValueError(f"Query {row['qa_id']} missing clean candidate answers for {missing}.")
            query = QueryItem(
                qa_id=row["qa_id"],
                question=row["question"],
                category=row["category"],
                group_id=row.get("group_id", ""),
                scene_id=row.get("scene_id", ""),
                image_path=row.get("image_path"),
                image_sha256=row.get("image_sha256"),
                direct_answers={m: str(direct[m]) for m in EXPERT_POOL},
            )
            img = _load_image_verified(query.image_path, query.image_sha256, allow_synthetic=mock)
            if policy_name == "all" and mode == "selective":
                results, unique_calls = evaluate_all_policies_shared(
                    query=query, image=img, backend=backend, icl_answers=icl_answers
                )
                out_row = {
                    "qa_id": query.qa_id,
                    "mode": mode,
                    "unique_review_calls": len(unique_calls),
                    "policies": {
                        name: {
                            "gate_active": res.gate_active,
                            "switched": res.switched,
                            "selected_model": res.selected_model,
                            "judge_selection": res.judge_selection,
                            "final_round_supports": list(res.final_round_supports),
                        }
                        for name, res in results.items()
                    },
                }
            else:
                target_policies = list(POLICIES.keys()) if policy_name == "all" else [policy_name]
                policy_out: dict[str, Any] = {}
                total_calls = 0
                for pname in target_policies:
                    res = execute_review_policy(
                        query=query,
                        image=img,
                        backend=backend,
                        policy=POLICIES[pname],
                        icl_answers=icl_answers,
                        mode=mode,
                        short_circuit_existential=short_circuit,
                    )
                    total_calls += len(res.calls)
                    policy_out[pname] = {
                        "gate_active": res.gate_active,
                        "switched": res.switched,
                        "selected_model": res.selected_model,
                        "judge_selection": res.judge_selection,
                        "final_round_supports": list(res.final_round_supports),
                    }
                out_row = {
                    "qa_id": query.qa_id,
                    "mode": mode,
                    "unique_review_calls": total_calls,
                    "policies": policy_out,
                }
            fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            written += 1

    print(f"Wrote {written} Stage-2 review records to {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vlm-routing",
        description="Expert Routing and Selective Verification CLI (offline audit, baselines, manifest runners, CPU demo).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run zero-GPU synthetic Stage-1 + Stage-2 plumbing demo.")

    p_s1 = sub.add_parser("verify-s1", help="Verify all 40-log Table 2/4/5 and Prop. 1/2 claims from S1.")
    p_s1.add_argument("--s1-zip", type=Path, default=None, help="Path to Supplementary_File_S1.zip")

    p_rt = sub.add_parser("compare-routers", help="Reproduce Table 3 question-only router baselines from S1.")
    p_rt.add_argument("--s1-zip", type=Path, default=None, help="Path to Supplementary_File_S1.zip")
    p_rt.add_argument("--draws", type=int, default=10000, help="Bootstrap resamples (default: 10000)")

    p_cand = sub.add_parser(
        "run-candidates",
        help="Run Stage-1 clean candidate generation on a JSONL manifest (--mock for CPU dry-run).",
    )
    p_cand.add_argument("--manifest", type=Path, required=True, help="Input JSONL manifest")
    p_cand.add_argument("--output", type=Path, required=True, help="Output candidate calls JSONL")
    p_cand.add_argument(
        "--models",
        nargs="+",
        choices=list(EXPERT_POOL),
        default=list(EXPERT_POOL),
        help="Expert models to run (default: 2B 4B 8B)",
    )
    p_cand.add_argument("--cache-dir", type=Path, default=None, help="Local HuggingFace cache dir")
    p_cand.add_argument("--gpu-uuid", type=str, default=None, help="Allocated GPU UUID")
    p_cand.add_argument(
        "--intervention",
        choices=("original", "blank", "shuffled"),
        default="original",
        help="Section 4.5.4 image intervention control (default: original)",
    )
    p_cand.add_argument(
        "--reword",
        action="store_true",
        help="Apply Section 4.5.6 meaning-preserving syntactic rewording templates",
    )
    p_cand.add_argument("--mock", action="store_true", help="Use zero-GPU deterministic MockBackend")

    p_rev = sub.add_parser(
        "run-reviews",
        help="Run Stage-2 selective/broad verification policies on a manifest (--mock for CPU dry-run).",
    )
    p_rev.add_argument("--manifest", type=Path, required=True, help="Input JSONL manifest")
    p_rev.add_argument(
        "--candidates",
        type=Path,
        default=None,
        help="Optional candidate_calls.jsonl produced by run-candidates",
    )
    p_rev.add_argument("--output", type=Path, required=True, help="Output review decisions JSONL")
    p_rev.add_argument(
        "--policy",
        choices=("all", *POLICIES.keys()),
        default="all",
        help="Policy to run (default: all, using 11-call shared evaluation in selective mode)",
    )
    p_rev.add_argument(
        "--mode",
        choices=("selective", "broad"),
        default="selective",
        help="Gate mode: selective (G_s + f_a) or broad (G_b + a_b(p, q))",
    )
    p_rev.add_argument(
        "--no-short-circuit",
        action="store_true",
        help="Disable Proposition 1 X(a_4) short-circuiting (runs w_l instead of w_s)",
    )
    p_rev.add_argument("--cache-dir", type=Path, default=None, help="Local HuggingFace cache dir")
    p_rev.add_argument("--gpu-uuid", type=str, default=None, help="Allocated GPU UUID")
    p_rev.add_argument("--mock", action="store_true", help="Use zero-GPU deterministic MockBackend")

    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo()
    if args.command == "verify-s1":
        return _cmd_verify_s1(args.s1_zip)
    if args.command == "compare-routers":
        return _cmd_compare_routers(args.s1_zip, args.draws)
    if args.command == "run-candidates":
        return _cmd_run_candidates(
            manifest=args.manifest,
            output=args.output,
            models=args.models,
            cache_dir=args.cache_dir,
            gpu_uuid=args.gpu_uuid,
            intervention=args.intervention,
            reword=args.reword,
            mock=args.mock,
        )
    if args.command == "run-reviews":
        return _cmd_run_reviews(
            manifest=args.manifest,
            candidates=args.candidates,
            output=args.output,
            policy_name=args.policy,
            mode=args.mode,
            short_circuit=not args.no_short_circuit,
            cache_dir=args.cache_dir,
            gpu_uuid=args.gpu_uuid,
            mock=args.mock,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
