"""Parameterized Stage-2 review operator O_p and shared-call runner (Equations (C.5)–(C.8))."""

from __future__ import annotations

import time
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from PIL import Image

from vlm_routing.backends.base import VLMBackend
from vlm_routing.routing.stage1 import classify_question_form, select_stage1_expert
from vlm_routing.types import (
    POLICIES,
    AnonymousLabel,
    ExpertId,
    QueryItem,
    ReviewCallRecord,
    ReviewPolicySpec,
    ReviewRole,
)
from vlm_routing.verification.anonymize import (
    anonymized_label_map,
    build_eligible_candidates,
    expert_to_label,
)
from vlm_routing.verification.contract import (
    build_review_prompt,
    parse_review_response,
    question_condition,
)
from vlm_routing.verification.patch import crop_question_patch
from vlm_routing.verification.predicates import (
    broad_gate_activated,
    existential_predicate,
    selective_gate_activated,
    selective_replacement_indicator,
)

AGENT_MAX_TOKENS = 384
JUDGE_MAX_TOKENS = 256


@dataclass(frozen=True)
class PolicyExecutionResult:
    """Output of evaluating a single Stage-2 policy on one query."""

    policy: str
    gate_active: bool
    switched: bool
    selected_model: ExpertId
    prediction: str
    final_round_supports: tuple[str, ...]
    judge_selection: str | None
    calls: tuple[ReviewCallRecord, ...]


def _proposal_payload(record: ReviewCallRecord) -> dict[str, Any]:
    """Format a completed reviewer call as an unverified prior proposal entry."""
    return {
        "source_id": record.call_id,
        "parsing_status": record.parsed.status,
        "fields_unverified": record.parsed.fields,
        "raw_unverified": record.response.text,
        "no_ground_truth_verification": True,
    }


def _invoke_reviewer_call(
    *,
    backend: VLMBackend,
    query: QueryItem,
    images: list[Image.Image],
    geometry: dict[str, Any],
    baseline_model: ExpertId,
    allowed_labels: list[AnonymousLabel],
    call_id: str,
    role: ReviewRole,
    history: list[dict[str, Any]],
    reviewer_model: ExpertId = "8B",
) -> ReviewCallRecord:
    form = classify_question_form(query.question)
    prompt_text = build_review_prompt(
        qa_id=query.qa_id,
        question=query.question,
        direct_answers=query.direct_answers,
        baseline_model=baseline_model,
        geometry=geometry,
        role=role,
        prior_proposals=history,
        input_form=form,
    )
    limit = JUDGE_MAX_TOKENS if role == "JUDGE" else AGENT_MAX_TOKENS
    t0 = time.perf_counter()
    output = backend.generate(reviewer_model, images, prompt_text, max_new_tokens=limit)
    elapsed = time.perf_counter() - t0
    parsed = parse_review_response(
        output.text,
        expected_condition=question_condition(query.question, input_form=form),
        allowed_labels=allowed_labels,
        role=role,
        finish_reason=output.finish_reason,
    )
    return ReviewCallRecord(
        qa_id=query.qa_id,
        call_id=call_id,
        role=role,
        prompt=prompt_text,
        history=history,
        response=output,
        parsed=parsed,
        seconds=elapsed,
    )


def execute_review_policy(
    *,
    query: QueryItem,
    image: Image.Image,
    backend: VLMBackend,
    policy: ReviewPolicySpec,
    icl_answers: Collection[str],
    mode: str = "selective",
    short_circuit_existential: bool = True,
) -> PolicyExecutionResult:
    """Execute Stage-2 operator O_p for one policy p on one query (Equations (C.5)–(C.8)).

    Parameters
    ----------
    mode:
        ``"selective"`` for Format-and-Consensus Gate G_s + f_a (Equations (C.7)–(C.8)),
        or ``"broad"`` for Broad Activation Rule G_b + a_b(p, q) (Equations (C.5)–(C.6)).
    short_circuit_existential:
        When True under ``mode="selective"``, implements Proposition 1 schedule
        ``w_s`` by omitting review when ``X(a_4) = 0``.
    """
    form = classify_question_form(query.question)
    baseline_model = select_stage1_expert(query.question)
    initial_answer = query.direct_answers[baseline_model]

    if mode == "selective":
        gate_active = selective_gate_activated(
            query.question, query.direct_answers, icl_answers, input_form=form
        )
    elif mode == "broad":
        gate_active = broad_gate_activated(
            query.question, query.direct_answers, icl_answers, input_form=form
        )
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'selective' or 'broad'.")

    if not gate_active:
        return PolicyExecutionResult(
            policy=policy.name,
            gate_active=False,
            switched=False,
            selected_model=baseline_model,
            prediction=initial_answer,
            final_round_supports=(),
            judge_selection=None,
            calls=(),
        )

    if mode == "selective" and short_circuit_existential:
        if not existential_predicate(query.direct_answers["4B"]):
            return PolicyExecutionResult(
                policy=policy.name,
                gate_active=True,
                switched=False,
                selected_model=baseline_model,
                prediction=initial_answer,
                final_round_supports=(),
                judge_selection=None,
                calls=(),
            )

    patch, geometry = crop_question_patch(image, query.question)
    images = [image] if patch is None else [image, patch]
    eligible = build_eligible_candidates(
        query.qa_id, query.question, query.direct_answers, input_form=form
    )
    allowed_labels: list[AnonymousLabel] = [entry["candidate"] for entry in eligible]

    round_records: dict[int, dict[str, ReviewCallRecord]] = {}
    ordered_agent_calls: list[ReviewCallRecord] = []

    for round_idx in range(1, policy.rounds + 1):
        round_records[round_idx] = {}
        for role in policy.roles:
            if round_idx == 1:
                history: list[dict[str, Any]] = []
            elif policy.peer_exchange:
                history = [
                    _proposal_payload(round_records[1]["A"]),
                    _proposal_payload(round_records[1]["B"]),
                ]
            else:
                history = [_proposal_payload(round_records[1][role])]

            call_id = f"{policy.name}_{role.lower()}_r{round_idx}"
            rec = _invoke_reviewer_call(
                backend=backend,
                query=query,
                images=images,
                geometry=geometry,
                baseline_model=baseline_model,
                allowed_labels=allowed_labels,
                call_id=call_id,
                role=role,
                history=history,
            )
            round_records[round_idx][role] = rec
            ordered_agent_calls.append(rec)

    judge_history = [_proposal_payload(rec) for rec in ordered_agent_calls]
    judge_rec = _invoke_reviewer_call(
        backend=backend,
        query=query,
        images=images,
        geometry=geometry,
        baseline_model=baseline_model,
        allowed_labels=allowed_labels,
        call_id=f"{policy.name}_judge",
        role="JUDGE",
        history=judge_history,
    )

    final_supports = tuple(
        round_records[policy.rounds][role].parsed.selection for role in policy.roles
    )
    all_calls = (*ordered_agent_calls, judge_rec)

    if mode == "selective":
        k_4 = expert_to_label(query.qa_id)["4B"]
        replaced = selective_replacement_indicator(
            gate_active=True,
            answer_4b=query.direct_answers["4B"],
            final_round_supports=final_supports,
            judge_selection=judge_rec.parsed.selection,
            target_label=k_4,
            eligible_labels=allowed_labels,
        )
        selected_model: ExpertId = "4B" if replaced else baseline_model
        return PolicyExecutionResult(
            policy=policy.name,
            gate_active=True,
            switched=replaced,
            selected_model=selected_model,
            prediction=query.direct_answers[selected_model],
            final_round_supports=final_supports,
            judge_selection=judge_rec.parsed.selection,
            calls=all_calls,
        )

    # Broad review mode a_b(p, q) (Equation C.6)
    cid_to_model = anonymized_label_map(query.qa_id)
    j_sel = judge_rec.parsed.selection
    if judge_rec.parsed.status == "parsed" and j_sel in allowed_labels:
        chosen_model = cid_to_model[j_sel]  # type: ignore[index]
        return PolicyExecutionResult(
            policy=policy.name,
            gate_active=True,
            switched=chosen_model != baseline_model,
            selected_model=chosen_model,
            prediction=query.direct_answers[chosen_model],
            final_round_supports=final_supports,
            judge_selection=j_sel,
            calls=all_calls,
        )
    return PolicyExecutionResult(
        policy=policy.name,
        gate_active=True,
        switched=False,
        selected_model=baseline_model,
        prediction=initial_answer,
        final_round_supports=final_supports,
        judge_selection=j_sel,
        calls=all_calls,
    )


def evaluate_all_policies_shared(
    *,
    query: QueryItem,
    image: Image.Image,
    backend: VLMBackend,
    icl_answers: Collection[str],
) -> tuple[dict[str, PolicyExecutionResult], list[ReviewCallRecord]]:
    """Run all four selective Stage-2 policies sharing first-round Agent outputs (Section 4.4).

    Executes the exact 11 unique call roles per activated query (eliminating the
    4 duplicate round-1 Agent calls across Independent 1, Independent 2, and
    Exchange 2, matching the 1,749 = 159 x 11 audit count on the 40-log cohort).
    """
    form = classify_question_form(query.question)
    baseline_model = select_stage1_expert(query.question)
    initial_answer = query.direct_answers[baseline_model]
    gate_active = selective_gate_activated(
        query.question, query.direct_answers, icl_answers, input_form=form
    )
    if not gate_active:
        inactive = {
            name: PolicyExecutionResult(
                policy=name,
                gate_active=False,
                switched=False,
                selected_model=baseline_model,
                prediction=initial_answer,
                final_round_supports=(),
                judge_selection=None,
                calls=(),
            )
            for name in POLICIES
        }
        return inactive, []

    patch, geometry = crop_question_patch(image, query.question)
    images = [image] if patch is None else [image, patch]
    eligible = build_eligible_candidates(
        query.qa_id, query.question, query.direct_answers, input_form=form
    )
    allowed: list[AnonymousLabel] = [entry["candidate"] for entry in eligible]
    unique_calls: list[ReviewCallRecord] = []

    def run_call(cid: str, role: ReviewRole, hist: list[dict[str, Any]]) -> ReviewCallRecord:
        rec = _invoke_reviewer_call(
            backend=backend,
            query=query,
            images=images,
            geometry=geometry,
            baseline_model=baseline_model,
            allowed_labels=allowed,
            call_id=cid,
            role=role,
            history=hist,
        )
        unique_calls.append(rec)
        return rec

    # 11 unique calls: 2 shared round-1 Agents + 9 policy-specific calls
    # (call_id strings preserve exact parity with archived S1/review_calls.jsonl source_id values)
    agent1_r1 = run_call("alpha_r1", "A", [])
    agent2_r1 = run_call("beta_r1", "B", [])
    ind1_judge = run_call(
        "independent_r1_judge", "JUDGE", [_proposal_payload(agent1_r1), _proposal_payload(agent2_r1)]
    )

    agent1_r2_ind = run_call("alpha_r2_independent", "A", [_proposal_payload(agent1_r1)])
    agent2_r2_ind = run_call("beta_r2_independent", "B", [_proposal_payload(agent2_r1)])
    ind2_judge = run_call(
        "independent_r2_judge",
        "JUDGE",
        [
            _proposal_payload(agent1_r1),
            _proposal_payload(agent2_r1),
            _proposal_payload(agent1_r2_ind),
            _proposal_payload(agent2_r2_ind),
        ],
    )

    agent1_r2_ex = run_call(
        "alpha_r2_exchange", "A", [_proposal_payload(agent1_r1), _proposal_payload(agent2_r1)]
    )
    agent2_r2_ex = run_call(
        "beta_r2_exchange", "B", [_proposal_payload(agent1_r1), _proposal_payload(agent2_r1)]
    )
    ex2_judge = run_call(
        "exchange_r2_judge",
        "JUDGE",
        [
            _proposal_payload(agent1_r1),
            _proposal_payload(agent2_r1),
            _proposal_payload(agent1_r2_ex),
            _proposal_payload(agent2_r2_ex),
        ],
    )

    single_ev = run_call("single_evidence", "SINGLE", [])
    single_judge = run_call("single_judge", "JUDGE", [_proposal_payload(single_ev)])

    k_4 = expert_to_label(query.qa_id)["4B"]
    policy_bundles = {
        "single": ((single_ev,), single_judge, (single_ev, single_judge)),
        "independent1": ((agent1_r1, agent2_r1), ind1_judge, (agent1_r1, agent2_r1, ind1_judge)),
        "independent2": (
            (agent1_r2_ind, agent2_r2_ind),
            ind2_judge,
            (agent1_r1, agent2_r1, agent1_r2_ind, agent2_r2_ind, ind2_judge),
        ),
        "exchange2": (
            (agent1_r2_ex, agent2_r2_ex),
            ex2_judge,
            (agent1_r1, agent2_r1, agent1_r2_ex, agent2_r2_ex, ex2_judge),
        ),
    }

    results: dict[str, PolicyExecutionResult] = {}
    for name, (final_agents, judge_rec, call_tuple) in policy_bundles.items():
        supports = tuple(rec.parsed.selection for rec in final_agents)
        replaced = selective_replacement_indicator(
            gate_active=True,
            answer_4b=query.direct_answers["4B"],
            final_round_supports=supports,
            judge_selection=judge_rec.parsed.selection,
            target_label=k_4,
            eligible_labels=allowed,
        )
        chosen: ExpertId = "4B" if replaced else baseline_model
        results[name] = PolicyExecutionResult(
            policy=name,
            gate_active=True,
            switched=replaced,
            selected_model=chosen,
            prediction=query.direct_answers[chosen],
            final_round_supports=supports,
            judge_selection=judge_rec.parsed.selection,
            calls=call_tuple,
        )
    return results, unique_calls
