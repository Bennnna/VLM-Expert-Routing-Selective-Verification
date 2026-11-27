"""JSONv4 parsers Pi_A, Pi_U, Pi_E, bijection Psi, and formatters Fmt_A/U/F/R (Section 3.2)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vlm_routing.types import ExpertId, OrdinalLevel, SufficiencyDecision

LEVELS: tuple[OrdinalLevel, ...] = ("LOW", "MEDIUM", "HIGH")
SUFFICIENCY_VALUES: tuple[SufficiencyDecision, ...] = ("SUFFICIENT", "INSUFFICIENT")

_LEVEL_TO_EXPERT: dict[OrdinalLevel, ExpertId] = {
    "LOW": "2B",
    "MEDIUM": "4B",
    "HIGH": "8B",
}


@dataclass(frozen=True)
class RoundRecord:
    """Single scene-level debate round record rho_t = (z_t^alpha, z_t^beta, b_t^alpha, b_t^beta, u_t)."""

    round_index: int
    alpha_safety: OrdinalLevel | None
    alpha_complexity: OrdinalLevel | None
    beta_safety: OrdinalLevel | None
    beta_complexity: OrdinalLevel | None
    alpha_argument: str
    beta_argument: str
    sufficiency: SufficiencyDecision | None


def level_to_expert(expert_level: OrdinalLevel | None) -> ExpertId | None:
    """Bijection Psi: {LOW, MEDIUM, HIGH, bot} -> {2B, 4B, 8B, bot} (Equation C.3)."""
    if expert_level is None:
        return None
    return _LEVEL_TO_EXPERT[expert_level]


def parse_assessment_field(
    text: str,
    field: str,
    *,
    finish_reason: str = "eos",
    duplicate_policy: str = "reject_all",
) -> tuple[OrdinalLevel | None, dict[str, Any]]:
    """Line-anchored case-insensitive key-value parser Pi_A for Safety / Complexity (Section 3.2)."""
    if duplicate_policy not in {"reject_all", "consistent_identical_only"}:
        raise ValueError(f"Unknown duplicate_policy: {duplicate_policy!r}")

    pattern = re.compile(
        r"^\s*" + re.escape(field) + r"\s*[:=]\s*(?:\[(LOW|MEDIUM|HIGH)\]|(LOW|MEDIUM|HIGH))\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    matches = list(pattern.finditer(text))
    values = [(m.group(1) or m.group(2)).upper() for m in matches]
    distinct = sorted(set(values))
    truncated = finish_reason != "eos"

    if not matches:
        level, code = None, "missing_assessment_field"
    elif len(matches) == 1:
        level = values[0]  # type: ignore[assignment]
        code = "explicit_bracketed_assessment_field" if matches[0].group(1) else "explicit_assessment_field"
    elif len(distinct) > 1:
        level, code = None, "duplicate_conflicting_assessment_field"
    else:
        code = "duplicate_identical_assessment_field"
        level = values[0] if duplicate_policy == "consistent_identical_only" else None  # type: ignore[assignment]

    return level, {
        "field": field,
        "level": level or "UNKNOWN",
        "code": f"{code}_truncated_output" if truncated else code,
        "match_count": len(matches),
        "distinct_values": distinct,
        "truncated": truncated,
    }


def _strict_json_object(text: str, required_keys: set[str], finish_reason: str) -> tuple[dict[str, Any] | None, str]:
    if finish_reason != "eos":
        return None, "incomplete_generation"

    def no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out

    try:
        obj = json.loads(text.strip(), object_pairs_hook=no_dups)
    except (ValueError, TypeError):
        return None, "malformed_json"

    if not isinstance(obj, dict) or set(obj.keys()) != required_keys:
        return None, "schema_mismatch"
    return obj, "strict_json"


def parse_sufficiency_json(
    text: str,
    *,
    finish_reason: str = "eos",
) -> tuple[SufficiencyDecision | None, dict[str, Any]]:
    """Strict JSON parser Pi_U for Judge sufficiency decision u_t (Equation C.2)."""
    obj, code = _strict_json_object(text, {"decision", "basis_code"}, finish_reason)
    if obj is None:
        return None, {"status": "invalid", "code": code}

    decision = obj.get("decision")
    basis = obj.get("basis_code")
    if not isinstance(decision, str) or decision not in SUFFICIENCY_VALUES:
        return None, {"status": "invalid", "code": "unknown_sufficiency_decision"}
    if not isinstance(basis, str) or not basis.strip():
        return None, {"status": "invalid", "code": "missing_basis_code"}
    return decision, {"status": "valid", "code": code, "basis_code": basis}  # type: ignore[return-value]


def parse_final_judgment(
    text: str,
    *,
    finish_reason: str = "eos",
) -> tuple[OrdinalLevel | None, dict[str, Any]]:
    """Strict JSONv4 parser Pi_E for final Expert Level e_SC (Equation C.3 and Section 4.5.1)."""
    obj, code = _strict_json_object(
        text, {"final_safety", "final_complexity", "expert_level"}, finish_reason
    )
    if obj is None:
        return None, {"status": "invalid", "code": code}

    for field in ("final_safety", "final_complexity", "expert_level"):
        val = obj.get(field)
        if not isinstance(val, str) or val not in LEVELS:
            return None, {"status": "invalid", "code": "unknown_level_value", "field": field}

    return obj["expert_level"], {  # type: ignore[return-value]
        "status": "valid",
        "code": code,
        "final_safety": obj["final_safety"],
        "final_complexity": obj["final_complexity"],
        "expert_level": obj["expert_level"],
    }


def format_agent_history(history: Sequence[RoundRecord]) -> str:
    """Zero-call formatter Fmt_A: prior risk/complexity + first 160 chars per Agent argument."""
    if not history:
        return "None (this is the first round)"
    lines = []
    for rec in history:
        lines.append(
            f"Round {rec.round_index}: "
            f"A1={rec.alpha_safety or 'UNKNOWN'}/{rec.alpha_complexity or 'UNKNOWN'} "
            f"({rec.alpha_argument[:160]}), "
            f"A2={rec.beta_safety or 'UNKNOWN'}/{rec.beta_complexity or 'UNKNOWN'} "
            f"({rec.beta_argument[:160]})"
        )
    return "\n".join(lines)


def format_sufficiency_history(history: Sequence[RoundRecord]) -> str:
    """Zero-call formatter Fmt_U: prior risk/complexity levels and sufficiency decisions."""
    if not history:
        return "None (this is the first frame)"
    return "\n".join(
        f"Frame {rec.round_index}: "
        f"A1={rec.alpha_safety or 'UNKNOWN'}/{rec.alpha_complexity or 'UNKNOWN'}, "
        f"A2={rec.beta_safety or 'UNKNOWN'}/{rec.beta_complexity or 'UNKNOWN'}, "
        f"Suff={rec.sufficiency or 'UNKNOWN'}"
        for rec in history
    )


def format_final_history(history: Sequence[RoundRecord]) -> str:
    """Zero-call formatter Fmt_F: safety levels, sufficiency, and first 100 chars per argument."""
    return "\n".join(
        f"Frame {rec.round_index}: A1 Safety={rec.alpha_safety or 'UNKNOWN'}, "
        f"A2 Safety={rec.beta_safety or 'UNKNOWN'}, Judge={rec.sufficiency or 'UNKNOWN'}\n"
        f"  A1: {rec.alpha_argument[:100]}\n"
        f"  A2: {rec.beta_argument[:100]}"
        for rec in history
    )


def format_routing_context(history: Sequence[RoundRecord]) -> str:
    """Zero-call formatter Fmt_R(H): last min(|H|, 3) rounds, <=200 chars each from alpha then beta."""
    recent = history[-min(len(history), 3) :]
    chunks = []
    for rec in recent:
        chunks.append(
            f"[Round {rec.round_index}] Agent A: {rec.alpha_argument[:200]}\n"
            f"[Round {rec.round_index}] Agent B: {rec.beta_argument[:200]}"
        )
    return "\n".join(chunks)
