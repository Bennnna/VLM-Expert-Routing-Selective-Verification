"""Metric helpers and paired physical-log cluster bootstrap (Section 4.1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from vlm_routing.routing.stage1 import parse_binary_label


def binary_prefix_accuracy(prediction: str, reference: str) -> int | None:
    """Initial Yes/No prefix agreement for binary-reference questions (Section 4.1).

    Returns ``None`` if the ground-truth reference is not binary-form.
    """
    ref_label = parse_binary_label(reference)
    if ref_label is None:
        return None
    pred_label = parse_binary_label(prediction)
    return int(pred_label == ref_label)


def paired_log_bootstrap_delta(
    *,
    scores_a: Mapping[str, float | None],
    scores_b: Mapping[str, float | None],
    qa_to_group: Mapping[str, str],
    draws: int = 10000,
    seed: int = 1729,
    n_simultaneous_tests: int = 9,
) -> dict[str, object]:
    """Item-weighted paired physical-log bootstrap with pointwise and simultaneous 95% intervals."""
    valid_ids = [qid for qid, val in scores_a.items() if val is not None]
    groups = sorted({qa_to_group[qid] for qid in valid_ids})
    by_group: dict[str, list[str]] = {g: [] for g in groups}
    for qid in valid_ids:
        by_group[qa_to_group[qid]].append(qid)

    deltas = {qid: float(scores_a[qid]) - float(scores_b[qid]) for qid in valid_ids}  # type: ignore[arg-type]
    group_sum = np.array([sum(deltas[q] for q in by_group[g]) for g in groups], dtype=np.float64)
    group_n = np.array([len(by_group[g]) for g in groups], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(draws, len(groups)))
    boot = group_sum[idx].sum(axis=1) / group_n[idx].sum(axis=1)

    alpha_sim = 0.05 / (2 * n_simultaneous_tests)
    return {
        "n_items": len(valid_ids),
        "n_logs": len(groups),
        "delta": float(sum(deltas.values()) / len(valid_ids)),
        "gains": sum(1 for v in deltas.values() if v > 1e-12),
        "losses": sum(1 for v in deltas.values() if v < -1e-12),
        "ties": sum(1 for v in deltas.values() if abs(v) <= 1e-12),
        "pointwise95": np.quantile(boot, [0.025, 0.975]).tolist(),
        f"simultaneous_{n_simultaneous_tests}_95": np.quantile(
            boot, [alpha_sim, 1.0 - alpha_sim]
        ).tolist(),
    }


def compute_rouge_l(prediction: str, references: Sequence[str]) -> float:
    """Compute max ROUGE-L F1 without stemming via rouge-score (optional [eval] extra)."""
    try:
        from rouge_score import rouge_scorer
    except ImportError as exc:
        raise ImportError(
            "ROUGE-L scoring requires optional dependencies: `pip install -e '.[eval]'`."
        ) from exc
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    return max(float(scorer.score(ref, prediction)["rougeL"].fmeasure) for ref in references)
