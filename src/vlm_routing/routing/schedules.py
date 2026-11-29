"""Proposition 1 call budgets and output-equivalent lower bound (Equations (2) and (C.9))."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScheduleBudgets:
    """Exact call counts for w_f, w_l, w_s, and universal lower bound over W_p."""

    n_total: int
    n_icl: int
    n_selective: int
    n_existential: int
    n_ex_distinct: int
    n_a_ex_distinct: int
    review_calls_per_item: int
    d_full: int
    d_lazy: int
    d_short: int
    d_e4_first: int
    d_lower_bound: int

    @property
    def savings_full_to_lazy(self) -> int:
        """d_t(w_f) - d_t(w_l) = 2n - n_c - |A_s| (Equation C.9)."""
        return self.d_full - self.d_lazy

    @property
    def savings_lazy_to_short(self) -> int:
        """d_t(w_l) - d_t(w_s) = d_p * (|A_s| - |A_e|) (Equation C.9)."""
        return self.d_lazy - self.d_short

    @property
    def savings_probe_order(self) -> int:
        """Candidate calls saved by probing E_8 before E_4 rather than E_4 before E_8."""
        return self.d_e4_first - self.d_short

    @property
    def short_is_optimal(self) -> bool:
        """True iff w_s achieves the universal output-equivalent lower bound over W_p."""
        return self.d_short == self.d_lower_bound


def compute_schedule_budgets(
    *,
    n_total: int,
    n_icl: int,
    n_selective: int,
    n_existential: int,
    n_ex_distinct: int,
    review_calls_per_item: int,
    n_a_ex_distinct: int | None = None,
) -> ScheduleBudgets:
    """Compute exact Proposition 1 call budgets and output-equivalent lower bound (Equation (2)).

    Parameters
    ----------
    n_total:
        Total cohort size ``n = |Q_c|``.
    n_icl:
        Open-form queries matching an ICL demonstration ``n_c = |I_c|``.
    n_selective:
        Selectively activated queries ``|A_s|``.
    n_existential:
        Activated queries whose 4B answer passes ``X(a_4) = 1`` (``|A_e|``).
    n_ex_distinct:
        Queries in ``I_c`` with ``X(a_4) = 1`` and ``a_4 != a_2`` (``n_e = |I_e|``).
    review_calls_per_item:
        Fixed review call bundle size ``d_p`` (2, 3, 5, or 5).
    n_a_ex_distinct:
        Cardinality ``|A_d|``; defaults to ``n_existential`` when all ``a_4 != a_2``.
    """
    a_ex_neq = n_existential if n_a_ex_distinct is None else n_a_ex_distinct
    if not (0 <= a_ex_neq <= n_existential <= n_selective <= n_icl <= n_total):
        raise ValueError("Invalid subset cardinalities: require |A_d|<=|A_e|<=|A_s|<=n_c<=n.")
    if not (0 <= n_ex_distinct <= n_icl):
        raise ValueError("Invalid n_e cardinality: require 0 <= n_e <= n_c.")
    if review_calls_per_item < 0:
        raise ValueError("review_calls_per_item must be non-negative.")

    d_p = review_calls_per_item
    d_full = 3 * n_total + d_p * n_selective
    d_lazy = n_total + n_icl + (1 + d_p) * n_selective
    d_short = n_total + n_icl + n_selective + d_p * n_existential
    d_e4_first = n_total + n_icl + n_ex_distinct + d_p * a_ex_neq
    d_lower_bound = n_total + n_icl + min(n_selective, n_ex_distinct) + d_p * a_ex_neq

    return ScheduleBudgets(
        n_total=n_total,
        n_icl=n_icl,
        n_selective=n_selective,
        n_existential=n_existential,
        n_ex_distinct=n_ex_distinct,
        n_a_ex_distinct=a_ex_neq,
        review_calls_per_item=d_p,
        d_full=d_full,
        d_lazy=d_lazy,
        d_short=d_short,
        d_e4_first=d_e4_first,
        d_lower_bound=d_lower_bound,
    )
