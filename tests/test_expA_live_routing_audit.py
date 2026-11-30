"""Independent CPU verification of the 39-scene live Context Decoupling & heterogeneous-agent audit."""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

AUDIT_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "expA_live_routing_audit.json"


def _paired_log_bootstrap(rows_a: list[dict], rows_b: list[dict], field: str, kind: str | None = None) -> tuple[float, list[float]]:
    by_a = {r["qa_id"]: r for r in rows_a}
    by_b = {r["qa_id"]: r for r in rows_b}
    ids = sorted(by_a)
    assert ids == sorted(by_b)
    groups = sorted({by_a[i]["group_id"] for i in ids})
    assert len(groups) == 39

    sums, counts = [], []
    for g in groups:
        qids = [i for i in ids if by_a[i]["group_id"] == g and (kind is None or by_a[i]["qa_kind"] == kind)]
        vals = [float(by_a[i][field]) - float(by_b[i][field]) for i in qids]
        sums.append(sum(vals))
        counts.append(len(vals))
    ss = np.asarray(sums, dtype=np.float64)
    nn = np.asarray(counts, dtype=np.float64)
    rng = np.random.default_rng(1729)
    idx = rng.integers(0, len(groups), size=(10000, len(groups)))
    dist = np.sort(ss[idx].sum(axis=1) / nn[idx].sum(axis=1))
    return float(ss.sum() / nn.sum()), [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))]


def test_expA_live_routing_audit_counts_metrics_and_bootstrap() -> None:
    data = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    scenes = data["scenes"]
    items = data["items"]
    summary = data["summary"]

    expected_conditions = [
        "legacy_tau1_live_coupled",
        "legacy_tau1_live_decoupled",
        "hetero_tau1_live_coupled",
        "hetero_tau1_live_decoupled",
    ]
    assert len(scenes) == 4 * 39
    assert len(items) == 4 * 117

    by_cond_scenes = {c: [s for s in scenes if s["condition"] == c] for c in expected_conditions}
    by_cond_items = {c: [x for x in items if x["condition"] == c] for c in expected_conditions}

    for cond in expected_conditions:
        srows = by_cond_scenes[cond]
        irows = by_cond_items[cond]
        assert len(srows) == 39
        assert len(irows) == 117
        assert all(s["status"] == "ok" and s["model_calls"] == 9 for s in srows)

        oo = [x for x in irows if x["qa_kind"] == "open_text"]
        bb = [x for x in irows if x["qa_kind"] == "yes_no"]
        assert len(oo) == 40 and len(bb) == 77

        assert abs(statistics.mean(x["spice"] for x in oo) - summary["quality"][cond]["spice_open"]) < 1e-12
        assert abs(statistics.mean(x["yes_no_prefix_accuracy"] for x in bb) - summary["quality"][cond]["prefix_binary"]) < 1e-12
        assert abs(statistics.mean(x["rouge_l"] for x in irows) - summary["quality"][cond]["rouge_all"]) < 1e-12

    # Verify exact 39/39 deterministic expert-selection agreement in both live pairs
    for c_cup, c_dec, expected_counts in [
        ("legacy_tau1_live_coupled", "legacy_tau1_live_decoupled", {"2B": 1, "4B": 38}),
        ("hetero_tau1_live_coupled", "hetero_tau1_live_decoupled", {"2B": 20, "4B": 19}),
    ]:
        sel_cup = {s["scene_id"]: s["selected_expert"] for s in by_cond_scenes[c_cup]}
        sel_dec = {s["scene_id"]: s["selected_expert"] for s in by_cond_scenes[c_dec]}
        assert sel_cup == sel_dec
        assert dict(Counter(sel_cup.values())) == expected_counts

    # Recompute paired physical-log bootstrap CIs (10,000 draws, seed 1729)
    for label, c_dec, c_cup in [
        ("legacy_live_decoupled_minus_coupled", "legacy_tau1_live_decoupled", "legacy_tau1_live_coupled"),
        ("hetero_live_decoupled_minus_coupled", "hetero_tau1_live_decoupled", "hetero_tau1_live_coupled"),
    ]:
        for key, field, kind in [
            ("spice_open", "spice", "open_text"),
            ("prefix_binary", "yes_no_prefix_accuracy", "yes_no"),
            ("rouge_all", "rouge_l", None),
        ]:
            diff, ci = _paired_log_bootstrap(by_cond_items[c_dec], by_cond_items[c_cup], field, kind)
            ref = summary["paired_bootstrap_contrasts"][label][key]
            assert abs(diff - ref["difference"]) < 1e-12
            assert abs(ci[0] - ref["ci95"][0]) < 1e-12
            assert abs(ci[1] - ref["ci95"][1]) < 1e-12
