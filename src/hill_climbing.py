"""
3. Hill-Climbing (Chapter 3, section 4.3; Minsky 1961).

Chapter algorithm (steepest ascent):
    nc = s                                    # current node
    Compare nc with ALL its neighbours and pick the best n' such that
    F(n') > F(nc)  ->  nc = n'
    If no such n' exists, stop.
    Return nc

Here we minimise the tour length, so "better" means a shorter tour.

Known weakness stated in the chapter (Figure 7): the result depends on the
starting point; from the wrong side of the hill we end on a LOCAL optimum.
`restarts` > 1 (random-restart hill-climbing) is a classical cure and is
provided as an easy extension; the base project uses restarts = 1.
"""
from __future__ import annotations

import random

from .neighborhoods import all_moves, apply_move
from .tsp import TSP, Tracker, Result


def hill_climbing(tsp: TSP, rng: random.Random, neighborhood: str = "swap",
                  restarts: int = 1) -> Result:
    tr = Tracker(tsp)
    moves = all_moves(tsp.n_free)
    it = 0

    for _ in range(restarts):
        cur = tsp.random_solution(rng)
        cur_len = tr.evaluate(cur)
        tr.update(cur, cur_len, it)

        while True:
            it += 1
            best_nb, best_nb_len = None, cur_len
            for mv in moves:                              # TOTAL neighbourhood
                nb = apply_move(cur, mv, neighborhood)
                L = tr.evaluate(nb)
                if L < best_nb_len:
                    best_nb, best_nb_len = nb, L
            if best_nb is None:                           # no better neighbour:
                break                                     # local optimum reached
            cur, cur_len = best_nb, best_nb_len
            tr.update(cur, cur_len, it)

    return tr.result("Hill climbing", it, dict(neighborhood=neighborhood, restarts=restarts))
