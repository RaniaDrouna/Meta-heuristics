"""
OPTIONAL reference solver (not one of the six required methods).

Held-Karp dynamic programming gives the TRUE optimum for 20 cities
(2^19 subsets x 19 end-cities, vectorised with NumPy, a couple of seconds, ~100 MB).
It is only used to measure how far each metaheuristic is from the optimum;
this is possible here because n is small. For n >= 30 or so it is not.
"""
from __future__ import annotations

import numpy as np

from .tsp import TSP


def held_karp(tsp: TSP) -> tuple[list[int], float]:
    m = tsp.n_free
    D = np.array(tsp.dist)
    d0 = D[0, 1:]                       # depot -> free city
    dd = D[1:, 1:]                      # free city -> free city
    full = 1 << m

    dp = np.full((full, m), np.inf)
    parent = np.full((full, m), -1, dtype=np.int8)
    for j in range(m):
        dp[1 << j, j] = d0[j]

    masks = np.arange(full, dtype=np.int64)
    popcount = np.zeros(full, dtype=np.int8)
    for b in range(m):
        popcount += ((masks >> b) & 1).astype(np.int8)

    for k in range(2, m + 1):
        layer = masks[popcount == k]
        for j in range(m):
            sel = layer[((layer >> j) & 1) == 1]
            prev = sel ^ (1 << j)
            cand = dp[prev] + dd[:, j][None, :]
            best_i = cand.argmin(axis=1)
            dp[sel, j] = cand[np.arange(len(sel)), best_i]
            parent[sel, j] = best_i

    final = dp[full - 1] + d0
    j = int(final.argmin())
    best = float(final[j])

    order, mask = [], full - 1
    while j != -1:
        order.append(j + 1)
        pj = int(parent[mask, j])
        mask ^= 1 << j
        j = pj
    return order[::-1], best
