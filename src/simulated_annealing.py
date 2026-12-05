"""
4. Simulated annealing (Chapter 3, section 4.4; Kirkpatrick et al. 1983).

Idea (chapter): an extension of Hill-Climbing that sometimes ACCEPTS A WORSE
neighbour, with a probability that shrinks as the "temperature" T decreases:
high T  -> exploration, low T -> exploitation.

Chapter algorithm, adapted to minimisation:
    n = initial node
    for each temperature T in the schedule:
        n' = random successor of an
        dE = cost(n') - cost(n)
        if dE < 0            -> n = n'                       (improvement)
        else n = n' only if  exp(-dE / T) >= r,  r = random(0,1)
    return n

Parameter choice follows the chapter's "Comment initialiser T ?":
  1. draw m random neighbours and average the positive deltas (mean_dE);
  2. choose an initial acceptance probability p0 and deduce
         p0 = exp(-mean_dE / T0)   ->   T0 = -mean_dE / ln(p0);
  3. geometric cooling  T_{k+1} = alpha * T_k,  alpha in [0.9, 0.9995];
  4. stop when T < T_min.

Two practical remarks (see README, "Notes on the chapter"):
  * the chapter writes the acceptance test with ΔE defined as "gain", which
    would make exp(-ΔE/T) >= 1 for a worse move; we use ΔE = cost increase > 0,
    so the probability is exp(-ΔE/T) < 1 as intended;
  * we do `iters_per_temp` moves at each temperature (a "plateau"), because a
    single move per temperature needs an enormous schedule to converge.
We also keep the best tour ever visited, since SA itself has no memory and may
end slightly above its best visited solution.
"""
from __future__ import annotations

import math
import random

from .neighborhoods import apply_move, random_move
from .tsp import TSP, Tracker, Result


def estimate_T0(tsp: TSP, rng: random.Random, tr: Tracker, neighborhood: str,
                p0: float, m_samples: int = 200) -> float:
    """T0 such that an average worsening move is accepted with probability p0."""
    deltas = []
    for _ in range(m_samples):
        s = tsp.random_solution(rng)
        nb = apply_move(s, random_move(tsp.n_free, rng), neighborhood)
        d = tr.evaluate(nb) - tr.evaluate(s)
        if d > 0:
            deltas.append(d)
    mean_delta = sum(deltas) / len(deltas)
    return -mean_delta / math.log(p0)


def simulated_annealing(tsp: TSP, rng: random.Random, neighborhood: str = "2opt",
                        p0: float = 0.8, alpha: float = 0.995, t_min: float = 0.1,
                        iters_per_temp: int = 30) -> Result:
    tr = Tracker(tsp)
    m = tsp.n_free

    T = estimate_T0(tsp, rng, tr, neighborhood, p0)
    T0 = T
    tr.evals = 0                                   # do not count the T0 estimation

    cur = tsp.random_solution(rng)
    cur_len = tr.evaluate(cur)
    tr.update(cur, cur_len, 0)

    it = 0
    while T > t_min:
        for _ in range(iters_per_temp):
            it += 1
            nb = apply_move(cur, random_move(m, rng), neighborhood)   # random successor
            nb_len = tr.evaluate(nb)
            delta = nb_len - cur_len
            if delta < 0 or math.exp(-delta / T) >= rng.random():     # acceptance rule
                cur, cur_len = nb, nb_len
                tr.update(cur, cur_len, it)
        T *= alpha                                                    # cooling

    return tr.result("Simulated annealing", it,
                     dict(neighborhood=neighborhood, p0=p0, T0=round(T0, 1), alpha=alpha,
                          t_min=t_min, iters_per_temp=iters_per_temp))
