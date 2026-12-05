import random

from .tsp import TSP, Tracker, Result


def random_search(tsp: TSP, rng: random.Random, n_iter: int = 100_000) -> Result:
    tr = Tracker(tsp)
    best = tsp.random_solution(rng)
    tr.update(best, tr.evaluate(best), 0) # memorizing the best solution found so far

    for it in range(1, n_iter + 1):
        s = tsp.random_solution(rng)          # S <- random candidate
        tr.update(s, tr.evaluate(s), it)      # keep it only if it beats Best

    return tr.result("Random search", n_iter, dict(n_iter=n_iter))