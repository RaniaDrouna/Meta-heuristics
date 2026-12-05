"""
2. Local search (Chapter 3, section 4.2 "La recherche locale").

Chapter pseudocode (generic framework):
    Input: initial solution s0 ;  t = 0
    Repeat
        Generate(C(s_t))              # candidates: partial OR total neighbourhood
        s_{t+1} = Select(C(s_t))      # choose one to replace the current solution
        t = t + 1
    Until stopping criterion
    Return best solution found

How we instantiate the framework:
  * Generate : a random SAMPLE of `sample_size` moves from the total
               neighbourhood (the "voisinage partiel" case of the pseudocode).
               Use sample_size=None to get the TOTAL neighbourhood, which
               reproduces the chapter's example (all swaps, 1000 iterations,
               Figure 6).
  * Select   : the best candidate of the sample; it replaces the current
               solution only if it is strictly better.
  * Stop     : fixed number of iterations (`n_iter`).

Difference with Hill-Climbing (next file): Hill-Climbing always scans the
total neighbourhood and stops at the first local optimum, while this local
search is budget-driven and, with a partial neighbourhood, keeps drawing fresh
samples, so it does not freeze on the first iteration without improvement.
"""
from __future__ import annotations

import random

from .neighborhoods import all_moves, apply_move
from .tsp import TSP, Tracker, Result


def local_search(tsp: TSP, rng: random.Random, n_iter: int = 1000,
                 neighborhood: str = "swap", sample_size: int | None = 30) -> Result:
    tr = Tracker(tsp)
    moves = all_moves(tsp.n_free)

    cur = tsp.random_solution(rng)                       # s0
    cur_len = tr.evaluate(cur)
    tr.update(cur, cur_len, 0)

    for it in range(1, n_iter + 1):
        # --- Generate(C(s_t)) ------------------------------------------------
        cand_moves = moves if sample_size is None else rng.sample(moves, min(sample_size, len(moves)))

        # --- Select(C(s_t)) --------------------------------------------------
        best_nb, best_nb_len = None, cur_len
        for mv in cand_moves:
            nb = apply_move(cur, mv, neighborhood)
            L = tr.evaluate(nb)
            if L < best_nb_len:
                best_nb, best_nb_len = nb, L

        if best_nb is not None:                          # s_{t+1}
            cur, cur_len = best_nb, best_nb_len
            tr.update(cur, cur_len, it)

    return tr.result("Local search", n_iter,
                     dict(n_iter=n_iter, neighborhood=neighborhood, sample_size=sample_size))
