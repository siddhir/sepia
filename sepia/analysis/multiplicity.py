"""Multiple-comparison corrections for the bootstrap's pair tests.

A column's pair tests are read in two families:

* the comparisons of every other model with the column's best, corrected
  by `holm` (family-wise error rate, alpha = 0.05). This is the
  confirmatory layer: a model whose adjusted p is not below alpha is
  "tied with the best";
* every pair of the column, corrected by `benjamini_hochberg`
  (false-discovery rate, q = 0.05). This is the who-beats-whom grid, an
  exploratory layer: among the pairs it calls significant, the expected
  share of false ones is at most q (under independence or positive
  dependence of the tests).

Both take the pairs' primary p-values (`sepia.analysis.bootstrap.
paired_difference`) and return adjusted p-values in input order; a test
is rejected when its adjusted p is below the family's level. An undefined
p-value (NaN, or None as a JSON report stores it) stays undefined and does
not count towards the family size m.

Plain Python with no third-party import, so the site's distiller
(`docs.leaderboard.significance`) uses these without the bootstrap's
scoring stack (torch).
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _sorted_defined(
    p_values: Sequence[float | None],
) -> tuple[list[float], list[int]]:
    """The p-values as floats (None -> NaN), and the indices of the defined
    ones in ascending order of p (stable, so tied p-values keep their
    input order; the adjusted values do not depend on it).
    """
    values = [math.nan if p is None else float(p) for p in p_values]
    order = sorted(
        (i for i, p in enumerate(values) if not math.isnan(p)),
        key=lambda i: values[i],
    )
    return values, order


def holm(p_values: Sequence[float | None]) -> list[float]:
    """Holm's step-down adjusted p-values, in input order.

    With the m defined p-values sorted ascending, p_(1) <= ... <= p_(m),
    the k-th adjusted value is max_{j <= k} min(1, (m - j + 1) p_(j)).
    Rejecting where it is below alpha controls the family-wise error rate
    at alpha under any dependence between the tests.
    """
    values, order = _sorted_defined(p_values)
    m = len(order)
    adjusted = [math.nan] * len(values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * values[i]))
        adjusted[i] = running
    return adjusted


def benjamini_hochberg(p_values: Sequence[float | None]) -> list[float]:
    """Benjamini-Hochberg step-up adjusted p-values, in input order.

    With the m defined p-values sorted ascending, the k-th adjusted value
    is min_{j >= k} min(1, m p_(j) / j). Rejecting where it is below q is
    the BH procedure at level q: it rejects the k smallest p-values for the
    largest k with p_(k) <= k q / m, and controls the false-discovery rate
    at q when the tests are independent or positively dependent
    (Benjamini & Hochberg 1995; Benjamini & Yekutieli 2001).
    """
    values, order = _sorted_defined(p_values)
    m = len(order)
    adjusted = [math.nan] * len(values)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        running = min(running, m * values[i] / (rank + 1))
        adjusted[i] = running
    return adjusted
