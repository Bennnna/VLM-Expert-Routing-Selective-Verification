"""Scene-level fixed tau-round debate-routing comparison baseline (Section 3.4, Eqs. C.1–C.3)."""

from __future__ import annotations

from vlm_routing.scene_baseline.protocol import (
    LEVELS,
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
from vlm_routing.scene_baseline.runner import (
    SceneRoutingError,
    SceneRoutingResult,
    run_scene_level_debate,
)

__all__ = [
    "LEVELS",
    "RoundRecord",
    "SceneRoutingError",
    "SceneRoutingResult",
    "format_agent_history",
    "format_final_history",
    "format_routing_context",
    "format_sufficiency_history",
    "level_to_expert",
    "parse_assessment_field",
    "parse_final_judgment",
    "parse_sufficiency_json",
    "run_scene_level_debate",
]
