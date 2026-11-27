"""Proposition 1 call budgets and output-equivalent lower bound (Equations 4 and C.9)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScheduleBudgets:
    """Exact call counts for sigma_full, sigma_lazy, sigma_short, and universal lower bound."""

    n_total: int
    n_icl: int
    n_selective: int
    n_existential: int
    n_ex_distinct: int
    n_a_ex_distinct: int
    review_calls_per_item: int
    c_full: int
    c_lazy: int
    c_short: int
    c_e4_first: int
    c_lower_bound: int

    @property
    def savings_full_to_lazy(self) -> int:
        """C(sigma_full) - C(sigma_lazy) = 2N - N_ICL - |A_S| (Equation C.9)."""
        return self.c_full - self.c_lazy

    @property
    def savings_lazy_to_short(self) -> int:
        """C(sigma_lazy) - C(sigma_short) = d_pi * (|A_S| - |A_EX|) (Equation C.9)."""
        return self.c_lazy - self.c_short

    @property
    def savings_probe_order(self) -> int:
        """Candidate calls saved by probing E_8 before E_4 rather than E_4 before E_8."""
        return self.c_e4_first - self.c_short

    @property
    def short_is_optimal(self) -> bool:
        """True iff sigma_short achieves the universal output-equivalent lower bound."""
        return self.c_short == self.c_lower_bound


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
    """Compute exact Proposition 1 call budgets and output-equivalent lower bound (Equation 4).

    Parameters
    ----------
    n_total:
        Total cohort size ``N = |Q|``.
    n_icl:
        Open-form queries matching an ICL demonstration ``N_ICL = |I_ICL|``.
    n_selective:
        Selectively activated queries ``|A_S|``.
    n_existential:
        Activated queries whose 4B answer passes ``EX(a_4) = 1`` (``|A_EX|``).
    n_ex_distinct:
        Queries in ``I_ICL`` with ``EX(a_4) = 1`` and ``a_4 != a_2`` (``N_EX^!=``).
    review_calls_per_item:
        Fixed review call bundle size ``d_pi`` (2, 3, 5, or 5).
    n_a_ex_distinct:
        Cardinality ``|A_EX^!=|``; defaults to ``n_existential`` when all ``a_4 != a_2``.
    """
    a_ex_neq = n_existential if n_a_ex_distinct is None else n_a_ex_distinct
    if not (0 <= a_ex_neq <= n_existential <= n_selective <= n_icl <= n_total):
        raise ValueError("Invalid subset cardinalities: require |A_EX^!=|<=|A_EX|<=|A_S|<=N_ICL<=N.")
    if not (0 <= n_ex_distinct <= n_icl):
        raise ValueError("Invalid N_EX^!= cardinality: require 0 <= N_EX^!= <= N_ICL.")
    if review_calls_per_item < 0:
        raise ValueError("review_calls_per_item must be non-negative.")

    d_pi = review_calls_per_item
    c_full = 3 * n_total + d_pi * n_selective
    c_lazy = n_total + n_icl + (1 + d_pi) * n_selective
    c_short = n_total + n_icl + n_selective + d_pi * n_existential
    c_e4_first = n_total + n_icl + n_ex_distinct + d_pi * a_ex_neq
    c_lower_bound = n_total + n_icl + min(n_selective, n_ex_distinct) + d_pi * a_ex_neq

    return ScheduleBudgets(
        n_total=n_total,
        n_icl=n_icl,
        n_selective=n_selective,
        n_existential=n_existential,
        n_ex_distinct=n_ex_distinct,
        n_a_ex_distinct=a_ex_neq,
        review_calls_per_item=d_pi,
        c_full=c_full,
        c_lazy=c_lazy,
        c_short=c_short,
        c_e4_first=c_e4_first,
        c_lower_bound=c_lower_bound,
    )
