"""Formal analytical identities: Equation (3), Equation (C.10), and Proposition 2 (Equation (4))."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreDecomposition:
    """Exact retrospective score-change decomposition (Equation 3)."""

    n_stratum: int
    n_gains: int
    n_losses: int
    n_non_neutral: int
    s_plus: float
    s_minus: float
    s_bar_plus: float
    s_bar_minus: float
    precision: float | None
    break_even_threshold: float | None
    mean_delta: float


def decompose_score_change(
    deltas_accepted: Sequence[float],
    n_stratum: int,
    *,
    tol: float = 1e-12,
) -> ScoreDecomposition:
    """Compute exact Equation (3) gain-loss decomposition including empty gain/loss sets."""
    if n_stratum <= 0:
        raise ValueError("n_stratum (n_s) must be strictly positive.")

    gains = [d for d in deltas_accepted if d > tol]
    losses = [-d for d in deltas_accepted if d < -tol]
    n_g = len(gains)
    n_l = len(losses)
    n_p = n_g + n_l
    s_plus = sum(gains)
    s_minus = sum(losses)
    s_bar_plus = s_plus / n_g if n_g > 0 else 0.0
    s_bar_minus = s_minus / n_l if n_l > 0 else 0.0

    if n_p > 0:
        precision: float | None = n_g / n_p
        threshold: float | None = s_bar_minus / (s_bar_plus + s_bar_minus)
        mean_delta = (n_p / n_stratum) * (precision * s_bar_plus - (1.0 - precision) * s_bar_minus)
    else:
        precision = None
        threshold = None
        mean_delta = 0.0

    return ScoreDecomposition(
        n_stratum=n_stratum,
        n_gains=n_g,
        n_losses=n_l,
        n_non_neutral=n_p,
        s_plus=s_plus,
        s_minus=s_minus,
        s_bar_plus=s_bar_plus,
        s_bar_minus=s_bar_minus,
        precision=precision,
        break_even_threshold=threshold,
        mean_delta=mean_delta,
    )


@dataclass(frozen=True)
class FrechetBounds:
    """Fréchet conjunction bounds on l(p) and g(p) (Equation C.10)."""

    l_lower: float
    l_upper: float
    g_lower: float
    g_upper: float


def frechet_conjunction_bounds(
    pass_probs_negative: Sequence[float],
    pass_probs_positive: Sequence[float],
) -> FrechetBounds:
    """Compute Equation (C.10) Fréchet bounds without assuming test independence."""
    if not pass_probs_negative or not pass_probs_positive:
        raise ValueError("Require at least one acceptance test (nu >= 1).")
    if len(pass_probs_negative) != len(pass_probs_positive):
        raise ValueError("pass_probs_negative and pass_probs_positive must have equal length.")
    nu = len(pass_probs_positive)
    for p in (*pass_probs_negative, *pass_probs_positive):
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Probability {p} outside [0, 1].")

    return FrechetBounds(
        l_lower=0.0,
        l_upper=min(pass_probs_negative),
        g_lower=max(0.0, sum(pass_probs_positive) - (nu - 1)),
        g_upper=min(pass_probs_positive),
    )


def cost_adjusted_utility(mean_score: float, mean_calls_per_query: float, lam: float) -> float:
    """Expected cost-adjusted utility v(p, w) = E[s(a_p(q), y)] - lambda * E[n(p, w)]."""
    if lam <= 0.0:
        raise ValueError("Per-call utility cost lambda must be strictly positive.")
    return mean_score - lam * mean_calls_per_query


def utility_difference_prop2(
    *,
    z_g: float,
    s_bar_d: float,
    d_1: int,
    d_2: int,
    lam: float,
) -> float:
    """Proposition 2 Equation (4): v(p') - v(p) = z_g * (s_bar_d - lambda * (d_{p'} - d_p))."""
    if not (0.0 < z_g <= 1.0):
        raise ValueError("Executed-review probability z_g must be in (0, 1].")
    if lam <= 0.0:
        raise ValueError("Per-call utility cost lambda must be strictly positive.")
    return z_g * (s_bar_d - lam * (d_2 - d_1))


def clopper_pearson_zero_upper(n_r: int, delta: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson upper limit z_bar_r = 1 - delta^(1/n_r) at n_x = 0 (Prop. 2)."""
    if n_r < 1:
        raise ValueError("Sample size n_r must be at least 1.")
    if not (0.0 < delta < 1.0):
        raise ValueError("Significance level delta must lie in (0, 1).")
    return 1.0 - (delta ** (1.0 / n_r))


def min_zero_disagreement_samples(z_u: float, delta: float = 0.05) -> int:
    """Minimum integer n_r >= ceil(ln(1/delta) / ln(1/(1 - z_u))) ensuring z_bar_r <= z_u."""
    if not (0.0 < z_u < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError("Target bound z_u and delta must lie in (0, 1).")
    return math.ceil(math.log(1.0 / delta) / math.log(1.0 / (1.0 - z_u)))
