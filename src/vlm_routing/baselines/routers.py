"""Table 3 question-only routing baselines (Uniform random, 5-fold Form CV, 5-fold Ridge CV)."""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vlm_routing.types import EXPERT_POOL, ExpertId

_TERM_RE = re.compile(r"(?u)\b\w\w+\b")
_FIRST_WORD_RE = re.compile(r"^\s*([a-zA-Z]+)")
_REQUEST_LEAD_RE = re.compile(r"^\s*(?:can|could|would|will)\s+you\b", re.IGNORECASE)

METRICS_EXPECTED: tuple[tuple[str, int], ...] = (
    ("spice", 2922),
    ("yes_no_prefix_accuracy", 11728),
    ("rouge_l", 14650),
)


@dataclass(frozen=True)
class RouterBaselineReport:
    """Evaluation summary for a question-only routing policy on the 40-log cohort."""

    name: str
    assignments: dict[str, int] | str
    spice: float
    binary_prefix: float
    rouge_l: float
    stage1_minus_policy: dict[str, dict[str, Any]] | None = None


def tokenize_terms(question: str) -> Counter[str]:
    """Word-level lowercase TF-IDF tokenizer matching Section 4.2."""
    return Counter(_TERM_RE.findall(question.lower()))


def _quantile_linear(sorted_vals: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def _paired_log_bootstrap(
    *,
    qa_to_group: Mapping[str, str],
    sorted_logs: Sequence[str],
    stage1_scores: Mapping[str, Mapping[str, Any]],
    policy_scores: Mapping[str, Mapping[str, Any]],
    draws: int = 10000,
    seed: int = 1729,
) -> dict[str, dict[str, Any]]:
    by_log: dict[str, list[str]] = defaultdict(list)
    for qid, group in qa_to_group.items():
        by_log[group].append(qid)

    out: dict[str, dict[str, Any]] = {}
    n_logs = len(sorted_logs)
    for metric, expected_n in METRICS_EXPECTED:
        log_s1 = np.array(
            [sum(stage1_scores[q][metric] for q in by_log[g] if stage1_scores[q][metric] is not None) for g in sorted_logs],
            dtype=np.float64,
        )
        log_pol = np.array(
            [sum(policy_scores[q][metric] for q in by_log[g] if policy_scores[q][metric] is not None) for g in sorted_logs],
            dtype=np.float64,
        )
        log_n = np.array(
            [sum(1 for q in by_log[g] if stage1_scores[q][metric] is not None) for g in sorted_logs],
            dtype=np.float64,
        )
        if int(log_n.sum()) != expected_n:
            raise ValueError(f"Expected {expected_n} items for {metric}, got {int(log_n.sum())}.")

        mean_s1 = float(log_s1.sum() / expected_n)
        mean_pol = float(log_pol.sum() / expected_n)
        rng = random.Random(seed)
        diffs: list[float] = []
        for _ in range(draws):
            idx = [rng.randrange(n_logs) for _ in range(n_logs)]
            tot_n = float(log_n[idx].sum())
            diffs.append(float((log_s1[idx].sum() - log_pol[idx].sum()) / tot_n))
        diffs.sort()
        out[metric] = {
            "diff": mean_s1 - mean_pol,
            "ci95": [_quantile_linear(diffs, 0.025), _quantile_linear(diffs, 0.975)],
        }
    return out


def _score_choice_map(
    choices: Mapping[str, ExpertId],
    expert_scores: Mapping[ExpertId, Mapping[str, Mapping[str, Any]]],
) -> tuple[float, float, float]:
    means: dict[str, float] = {}
    for metric, expected_n in METRICS_EXPECTED:
        vals = [
            float(expert_scores[choices[qid]][qid][metric])
            for qid in choices
            if expert_scores[choices[qid]][qid][metric] is not None
        ]
        if len(vals) != expected_n:
            raise ValueError(f"Metric {metric}: expected {expected_n} scored items, got {len(vals)}.")
        means[metric] = sum(vals) / expected_n
    return means["spice"], means["yes_no_prefix_accuracy"], means["rouge_l"]


def evaluate_uniform_random(
    qa_ids: Sequence[str],
    expert_scores: Mapping[ExpertId, Mapping[str, Mapping[str, Any]]],
) -> RouterBaselineReport:
    """Analytical expectation of uniform random assignment (1/3 each) over {2B, 4B, 8B}."""
    means: dict[str, float] = {}
    for metric, expected_n in METRICS_EXPECTED:
        per_item = [
            sum(float(expert_scores[m][qid][metric]) for m in EXPERT_POOL) / len(EXPERT_POOL)
            for qid in qa_ids
            if expert_scores["2B"][qid][metric] is not None
        ]
        if len(per_item) != expected_n:
            raise ValueError(f"Expected {expected_n} items for {metric}, got {len(per_item)}.")
        means[metric] = sum(per_item) / expected_n
    return RouterBaselineReport(
        name="Uniform random (expectation)",
        assignments="1/3 each",
        spice=means["spice"],
        binary_prefix=means["yes_no_prefix_accuracy"],
        rouge_l=means["rouge_l"],
    )


def _form_feature(question: str) -> tuple[str, bool]:
    match = _FIRST_WORD_RE.match(question)
    first_word = match.group(1).lower() if match else ""
    is_req_lead = _REQUEST_LEAD_RE.match(question) is not None
    return first_word, is_req_lead


def evaluate_form_classifiers_cv(
    questions: Mapping[str, Mapping[str, Any]],
    expert_scores: Mapping[ExpertId, Mapping[str, Mapping[str, Any]]],
) -> tuple[RouterBaselineReport, RouterBaselineReport]:
    """5-fold physical-log-disjoint question-form classifiers (item-tie vs fold-mean, Table 3)."""
    sorted_logs = sorted({q["group_id"] for q in questions.values()})
    log_to_fold = {g: i % 5 for i, g in enumerate(sorted_logs)}

    oof_mean: dict[str, ExpertId] = {}
    oof_vote: dict[str, ExpertId] = {}

    for fold in range(5):
        train_ids = [qid for qid, q in questions.items() if log_to_fold[q["group_id"]] != fold]
        test_ids = [qid for qid, q in questions.items() if log_to_fold[q["group_id"]] == fold]

        by_feat: dict[tuple[str, bool], list[str]] = defaultdict(list)
        for qid in train_ids:
            by_feat[_form_feature(questions[qid]["question"])].append(qid)

        mean_rule: dict[tuple[str, bool], ExpertId] = {}
        vote_rule: dict[tuple[str, bool], ExpertId] = {}
        for feat, qids in by_feat.items():
            # Ties resolve toward smaller model via EXPERT_POOL order ("2B", "4B", "8B")
            best_m_mean = max(
                EXPERT_POOL,
                key=lambda m: (
                    sum(float(expert_scores[m][qid]["rouge_l"]) for qid in qids) / len(qids),
                    -EXPERT_POOL.index(m),
                ),
            )
            mean_rule[feat] = best_m_mean

            votes: Counter[ExpertId] = Counter()
            for qid in qids:
                winner = max(
                    EXPERT_POOL,
                    key=lambda m: (float(expert_scores[m][qid]["rouge_l"]), -EXPERT_POOL.index(m)),
                )
                votes[winner] += 1
            vote_rule[feat] = max(
                EXPERT_POOL,
                key=lambda m: (votes[m], -EXPERT_POOL.index(m)),
            )

        for qid in test_ids:
            feat = _form_feature(questions[qid]["question"])
            oof_mean[qid] = mean_rule.get(feat, "8B")
            oof_vote[qid] = vote_rule.get(feat, "2B")

    sp_v, bp_v, rl_v = _score_choice_map(oof_vote, expert_scores)
    sp_m, bp_m, rl_m = _score_choice_map(oof_mean, expert_scores)
    return (
        RouterBaselineReport(
            name="Question-form classifier (item-tie to 2B)",
            assignments=dict(Counter(oof_vote.values())),
            spice=sp_v,
            binary_prefix=bp_v,
            rouge_l=rl_v,
        ),
        RouterBaselineReport(
            name="Question-form classifier (fold-mean)",
            assignments=dict(Counter(oof_mean.values())),
            spice=sp_m,
            binary_prefix=bp_m,
            rouge_l=rl_m,
        ),
    )


def evaluate_ridge_router_cv(
    questions: Mapping[str, Mapping[str, Any]],
    expert_scores: Mapping[ExpertId, Mapping[str, Mapping[str, Any]]],
    stage1_scores: Mapping[str, Mapping[str, Any]],
    *,
    ridge_lambda: float = 1.0,
    bootstrap_draws: int = 10000,
    bootstrap_seed: int = 1729,
) -> RouterBaselineReport:
    """5-fold physical-log-disjoint L2 ridge score-prediction router on word TF-IDF (Section 4.2)."""
    sorted_logs = sorted({q["group_id"] for q in questions.values()})
    log_to_fold = {g: i % 5 for i, g in enumerate(sorted_logs)}
    oof_choice: dict[str, ExpertId] = {}

    for fold in range(5):
        train_ids = [qid for qid, q in questions.items() if log_to_fold[q["group_id"]] != fold]
        test_ids = [qid for qid, q in questions.items() if log_to_fold[q["group_id"]] == fold]

        df: Counter[str] = Counter()
        train_terms: dict[str, Counter[str]] = {}
        for qid in train_ids:
            toks = tokenize_terms(questions[qid]["question"])
            train_terms[qid] = toks
            for term in toks:
                df[term] += 1

        vocab = sorted(df.keys())
        v_idx = {w: i for i, w in enumerate(vocab)}
        n_tr = len(train_ids)
        idf = np.array(
            [1.0 + math.log((1.0 + n_tr) / (1.0 + df[w])) for w in vocab], dtype=np.float64
        )
        dim = len(vocab)

        x_tr = np.zeros((n_tr, dim + 1), dtype=np.float64)
        x_tr[:, -1] = 1.0
        for row_i, qid in enumerate(train_ids):
            toks = train_terms[qid]
            if toks:
                idxs = [v_idx[w] for w in toks]
                vals = np.array([toks[w] for w in toks], dtype=np.float64) * idf[idxs]
                norm = float(np.linalg.norm(vals))
                if norm > 0.0:
                    x_tr[row_i, idxs] = vals / norm

        y_tr = np.array(
            [[float(expert_scores[m][qid]["rouge_l"]) for m in EXPERT_POOL] for qid in train_ids],
            dtype=np.float64,
        )
        reg = np.eye(dim + 1, dtype=np.float64)
        reg[-1, -1] = 0.0
        weights = np.linalg.solve(x_tr.T @ x_tr + ridge_lambda * reg, x_tr.T @ y_tr)

        n_te = len(test_ids)
        x_te = np.zeros((n_te, dim + 1), dtype=np.float64)
        x_te[:, -1] = 1.0
        for row_i, qid in enumerate(test_ids):
            toks = tokenize_terms(questions[qid]["question"])
            idxs = [v_idx[w] for w in toks if w in v_idx]
            if idxs:
                vals = np.array([toks[w] for w in toks if w in v_idx], dtype=np.float64) * idf[idxs]
                norm = float(np.linalg.norm(vals))
                if norm > 0.0:
                    x_te[row_i, idxs] = vals / norm

        preds = x_te @ weights
        for row_i, qid in enumerate(test_ids):
            best_j = 0
            for j in (1, 2):
                if preds[row_i, j] > preds[row_i, best_j]:
                    best_j = j
            oof_choice[qid] = EXPERT_POOL[best_j]

    sp, bp, rl = _score_choice_map(oof_choice, expert_scores)
    ridge_sel = {qid: expert_scores[oof_choice[qid]][qid] for qid in oof_choice}
    qa_to_group = {qid: q["group_id"] for qid, q in questions.items()}
    contrasts = _paired_log_bootstrap(
        qa_to_group=qa_to_group,
        sorted_logs=sorted_logs,
        stage1_scores=stage1_scores,
        policy_scores=ridge_sel,
        draws=bootstrap_draws,
        seed=bootstrap_seed,
    )
    return RouterBaselineReport(
        name="5-fold CV Ridge (32 train logs/fold)",
        assignments=dict(Counter(oof_choice.values())),
        spice=sp,
        binary_prefix=bp,
        rouge_l=rl,
        stage1_minus_policy=contrasts,
    )


def evaluate_nearest_neighbor_tfidf(
    dev_questions: Mapping[str, Mapping[str, Any]],
    dev_expert_scores: Mapping[ExpertId, Mapping[str, Mapping[str, Any]]],
    eval_questions: Mapping[str, Mapping[str, Any]],
    eval_expert_scores: Mapping[ExpertId, Mapping[str, Mapping[str, Any]]],
    *,
    enforce_expected_counts: bool = False,
) -> tuple[RouterBaselineReport, dict[str, ExpertId]]:
    """Development-only 1-NN word TF-IDF cosine router (Section 4.2, Table 3).

    Fits smoothed IDF and per-question ROUGE-L winners strictly on the disjoint
    development split (e.g., 4 development logs / 12 QAs), then assigns each
    evaluation question to the nearest development neighbor's winner (falling
    back to the development majority winner when cosine similarity is 0).
    """
    dev_logs = {q["group_id"] for q in dev_questions.values() if q.get("group_id")}
    eval_logs = {q["group_id"] for q in eval_questions.values() if q.get("group_id")}
    if dev_logs & eval_logs:
        raise ValueError(
            f"Development and evaluation physical logs overlap: {sorted(dev_logs & eval_logs)}"
        )
    if not dev_questions or not eval_questions:
        raise ValueError("Both dev_questions and eval_questions must be non-empty.")

    labels: dict[str, ExpertId] = {
        qid: max(
            EXPERT_POOL,
            key=lambda m: (float(dev_expert_scores[m][qid]["rouge_l"]), -EXPERT_POOL.index(m)),
        )
        for qid in dev_questions
    }
    prior = Counter(labels.values())
    fallback: ExpertId = max(EXPERT_POOL, key=lambda m: (prior[m], -EXPERT_POOL.index(m)))

    df: Counter[str] = Counter()
    for q in dev_questions.values():
        for term in tokenize_terms(q["question"]):
            df[term] += 1
    n_dev = len(dev_questions)
    idf = {t: 1.0 + math.log((1.0 + n_dev) / (1.0 + count)) for t, count in df.items()}

    def _tfidf_vec(question: str) -> dict[str, float]:
        weights = {t: n * idf[t] for t, n in tokenize_terms(question).items() if t in idf}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm <= 0.0:
            return {}
        return {t: w / norm for t, w in weights.items()}

    dev_sorted = sorted(dev_questions)
    dev_vecs = {qid: _tfidf_vec(dev_questions[qid]["question"]) for qid in dev_sorted}

    choices: dict[str, ExpertId] = {}
    for qid, row in eval_questions.items():
        vec = _tfidf_vec(row["question"])
        best_qid = dev_sorted[0]
        best_sim = -1.0
        for d_qid in dev_sorted:
            sim = math.fsum(w * dev_vecs[d_qid].get(t, 0.0) for t, w in vec.items())
            if sim > best_sim:
                best_sim = sim
                best_qid = d_qid
        choices[qid] = labels[best_qid] if best_sim > 0.0 else fallback

    if enforce_expected_counts:
        sp, bp, rl = _score_choice_map(choices, eval_expert_scores)
    else:
        def _mean_metric(metric: str) -> float:
            vals = [
                float(eval_expert_scores[choices[qid]][qid][metric])
                for qid in choices
                if eval_expert_scores[choices[qid]][qid].get(metric) is not None
            ]
            return sum(vals) / len(vals) if vals else 0.0

        sp = _mean_metric("spice")
        bp = _mean_metric("yes_no_prefix_accuracy")
        rl = _mean_metric("rouge_l")

    report = RouterBaselineReport(
        name=f"1-NN TF-IDF ({len(dev_logs) or n_dev} dev logs, {n_dev} questions)",
        assignments=dict(Counter(choices.values())),
        spice=sp,
        binary_prefix=bp,
        rouge_l=rl,
    )
    return report, choices


def evaluate_all_table3_baselines(
    questions: Mapping[str, Mapping[str, Any]],
    expert_scores: Mapping[ExpertId, Mapping[str, Mapping[str, Any]]],
    stage1_scores: Mapping[str, Mapping[str, Any]],
    *,
    dev_questions: Mapping[str, Mapping[str, Any]] | None = None,
    dev_expert_scores: Mapping[ExpertId, Mapping[str, Mapping[str, Any]]] | None = None,
    bootstrap_draws: int = 10000,
    bootstrap_seed: int = 1729,
) -> list[RouterBaselineReport]:
    """Run all S1-reproducible Table 3 baselines (Random, Form-CV x2, 1-NN TF-IDF, Ridge-CV)."""
    qa_ids = list(questions.keys())
    uniform = evaluate_uniform_random(qa_ids, expert_scores)
    form_vote, form_mean = evaluate_form_classifiers_cv(questions, expert_scores)
    out: list[RouterBaselineReport] = [uniform, form_vote, form_mean]
    if dev_questions is not None and dev_expert_scores is not None:
        nn1, _ = evaluate_nearest_neighbor_tfidf(
            dev_questions,
            dev_expert_scores,
            questions,
            expert_scores,
            enforce_expected_counts=True,
        )
        out.append(nn1)
    ridge = evaluate_ridge_router_cv(
        questions,
        expert_scores,
        stage1_scores,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=bootstrap_seed,
    )
    out.append(ridge)
    return out
