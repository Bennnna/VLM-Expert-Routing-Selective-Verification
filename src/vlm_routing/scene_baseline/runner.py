"""Fixed tau-round scene-level debate router (Section 3.4 and Section 4.5.1 control-flow contract)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image

from vlm_routing.backends.base import VLMBackend
from vlm_routing.routing.stage1 import build_expert_prompt
from vlm_routing.scene_baseline.protocol import (
    RoundRecord,
    format_agent_history,
    format_final_history,
    format_routing_context,
    format_sufficiency_history,
    level_to_expert,
    parse_assessment_field,
    parse_final_judgment,
    parse_sufficiency_json,
)
from vlm_routing.types import ExpertId, OrdinalLevel, QueryItem


class SceneRoutingError(RuntimeError):
    """Raised when final Judge selection yields m_s = bot (no default or retry)."""


@dataclass(frozen=True)
class SceneRoutingResult:
    """Output of a valid fixed tau-round scene-level debate run (5 * tau + 1 + n_q calls)."""

    selected_level: OrdinalLevel
    selected_expert: ExpertId
    history: tuple[RoundRecord, ...]
    answers: dict[str, str]
    total_calls: int
    context_coupled: bool


def run_scene_level_debate(
    *,
    image: Image.Image,
    questions: Sequence[QueryItem],
    backend: VLMBackend,
    rounds: int = 3,
    couple_context: bool = True,
    agent1_key: str = "llava",
    agent2_key: str = "8B",
    judge_key: str = "llava",
) -> SceneRoutingResult:
    """Execute the fixed tau-round scene-level debate baseline (Section 3.4, Equations C.1–C.3).

    Executes exactly ``rounds`` (tau) debate iterations without early stopping, then
    one final Judge call. If ``U_e`` fails (``m_s = bot``), raises
    :class:`SceneRoutingError` immediately without invoking any answer expert
    or substituting a default model (Section 3.4 and Section 4.5.1).
    """
    if rounds < 1:
        raise ValueError("rounds (tau) must be at least 1.")

    q_block = "\n".join(f"- [{q.category.upper()}] {q.question}" for q in questions)
    history: list[RoundRecord] = []
    call_count = 0

    for t in range(1, rounds + 1):
        prior_agent = format_agent_history(history)
        assess_prompt = (
            "Assess safety risk (LOW/MEDIUM/HIGH) and scene complexity (LOW/MEDIUM/HIGH) "
            f"for the driving scene.\nQuestions:\n{q_block}\nPrior History:\n{prior_agent}"
        )
        res_a = backend.generate(agent1_key, [image], assess_prompt, max_new_tokens=256)
        res_b = backend.generate(agent2_key, [image], assess_prompt, max_new_tokens=256)
        call_count += 2

        a_saf, _ = parse_assessment_field(res_a.text, "Safety", finish_reason=res_a.finish_reason)
        a_cmp, _ = parse_assessment_field(
            res_a.text, "Complexity", finish_reason=res_a.finish_reason
        )
        b_saf, _ = parse_assessment_field(res_b.text, "Safety", finish_reason=res_b.finish_reason)
        b_cmp, _ = parse_assessment_field(
            res_b.text, "Complexity", finish_reason=res_b.finish_reason
        )

        a_excerpt = res_a.text[:200]
        b_excerpt = res_b.text[:200]
        arg_prompt_a = (
            f"Provide a concise routing argument.\nQuestions:\n{q_block}\n"
            f"Your Assessment: {a_saf}/{a_cmp} ({a_excerpt})\n"
            f"Peer Assessment: {b_saf}/{b_cmp} ({b_excerpt})\n"
            f"Prior History:\n{prior_agent}"
        )
        arg_prompt_b = (
            f"Provide a concise routing argument.\nQuestions:\n{q_block}\n"
            f"Your Assessment: {b_saf}/{b_cmp} ({b_excerpt})\n"
            f"Peer Assessment: {a_saf}/{a_cmp} ({a_excerpt})\n"
            f"Prior History:\n{prior_agent}"
        )
        arg_a = backend.generate(agent1_key, [image], arg_prompt_a, max_new_tokens=256)
        arg_b = backend.generate(agent2_key, [image], arg_prompt_b, max_new_tokens=256)
        call_count += 2

        prior_suff = format_sufficiency_history(history)
        suff_prompt = (
            "Return strict JSON with keys decision (SUFFICIENT|INSUFFICIENT) and basis_code.\n"
            f"Questions:\n{q_block}\nRound {t}: A1={a_saf}/{a_cmp} ({arg_a.text[:200]}), "
            f"A2={b_saf}/{b_cmp} ({arg_b.text[:200]})\nPrior:\n{prior_suff}"
        )
        suff_res = backend.generate(judge_key, [image], suff_prompt, max_new_tokens=96)
        call_count += 1
        suff_dec, suff_diag = parse_sufficiency_json(
            suff_res.text, finish_reason=suff_res.finish_reason
        )

        history.append(
            RoundRecord(
                round_index=t,
                agent1_safety=a_saf,
                agent1_complexity=a_cmp,
                agent2_safety=b_saf,
                agent2_complexity=b_cmp,
                agent1_argument=arg_a.text,
                agent2_argument=arg_b.text,
                sufficiency=suff_dec,
                sufficiency_diagnostic=suff_diag,
            )
        )

    final_prompt = (
        "Return strict JSON with keys final_safety, final_complexity, expert_level "
        "(each LOW|MEDIUM|HIGH).\n"
        f"Questions:\n{q_block}\nHistory:\n{format_final_history(history)}"
    )
    final_res = backend.generate(judge_key, [image], final_prompt, max_new_tokens=160)
    call_count += 1
    selected_level, diag = parse_final_judgment(
        final_res.text, finish_reason=final_res.finish_reason
    )
    selected_expert = level_to_expert(selected_level)
    if selected_level is None or selected_expert is None:
        raise SceneRoutingError(
            f"Invalid final scene-level expert selection (m_s=bot): {diag['code']}"
        )

    debate_text = format_routing_context(history) if couple_context else ""
    answers: dict[str, str] = {}
    for q in questions:
        prompt_text = build_expert_prompt(q.question, q.category, debate_observations=debate_text)
        ans = backend.generate(selected_expert, [image], prompt_text, max_new_tokens=256)
        call_count += 1
        answers[q.qa_id] = ans.text

    return SceneRoutingResult(
        selected_level=selected_level,
        selected_expert=selected_expert,
        history=tuple(history),
        answers=answers,
        total_calls=call_count,
        context_coupled=couple_context,
    )
