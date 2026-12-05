import csv
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path


# --------------------------------------------------------------------------- #
#  Problem instance                                                           #
# --------------------------------------------------------------------------- #
@dataclass
class TSP:
    names: list[str]                    # names[0] is the start/depot city
    coords: list[tuple[float, float]]   # (x_km, y_km)
    dist: list[list[float]]             # symmetric distance matrix (km)

    @property
    def n_cities(self) -> int:
        return len(self.names)

    @property
    def n_free(self) -> int:
        """Number of cities that are permuted (everything except the depot)."""
        return self.n_cities - 1

    # ---- objective function ------------------------------------------------
    def length(self, perm) -> float:
        """Length of the closed tour  depot -> perm[0] -> ... -> perm[-1] -> depot."""
        d = self.dist
        prev = 0
        total = 0.0
        for c in perm:
            total += d[prev][c]
            prev = c
        return total + d[prev][0]

    # ---- helpers -----------------------------------------------------------
    def random_solution(self, rng: random.Random) -> list[int]:
        perm = list(range(1, self.n_cities))
        rng.shuffle(perm)
        return perm

    def route(self, perm) -> list[int]:
        """Full closed route including the depot at both ends."""
        return [0, *perm, 0]

    def route_names(self, perm) -> list[str]:
        return [self.names[i] for i in self.route(perm)]


def load_tsp(csv_path: str | Path, start_city: str = "Algiers") -> TSP:
    """Read the CSV (city, lat, lon, x_km, y_km) and build the instance.

    The start city is moved to index 0 so that a solution is simply a
    permutation of indices 1..n-1.
    """
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((r["city"], float(r["x_km"]), float(r["y_km"])))

    idx = next((i for i, r in enumerate(rows) if r[0].lower() == start_city.lower()), None)
    if idx is None:
        raise ValueError(f"Start city '{start_city}' not found in {csv_path}")
    rows.insert(0, rows.pop(idx))

    names = [r[0] for r in rows]
    coords = [(r[1], r[2]) for r in rows]
    n = len(rows)
    dist = [[math.dist(coords[i], coords[j]) for j in range(n)] for i in range(n)]
    return TSP(names, coords, dist)


# --------------------------------------------------------------------------- #
#  Result container + tracker shared by all algorithms                        #
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    algorithm: str
    perm: list[int]
    length: float
    # one entry each time the best-so-far improves: (iteration, evaluations, best_length)
    history: list[tuple[int, int, float]]
    n_evals: int
    n_iter: int
    seconds: float
    params: dict = field(default_factory=dict)


class Tracker:
    """Counts objective evaluations and remembers the best solution found.

    Using the same tracker everywhere guarantees that all algorithms are
    measured identically (fair comparison in the convergence plot).
    """

    def __init__(self, tsp: TSP):
        self.tsp = tsp
        self.evals = 0
        self.best_perm: list[int] | None = None
        self.best_len = math.inf
        self.history: list[tuple[int, int, float]] = []
        self._t0 = time.perf_counter()

    def evaluate(self, perm) -> float:
        self.evals += 1
        return self.tsp.length(perm)

    def update(self, perm, length: float, iteration: int) -> bool:
        """Record `perm` if it is a new best. Returns True when it is."""
        if length < self.best_len - 1e-9:
            self.best_len = length
            self.best_perm = list(perm)
            self.history.append((iteration, self.evals, length))
            return True
        return False

    def result(self, name: str, n_iter: int, params: dict) -> Result:
        return Result(
            algorithm=name,
            perm=self.best_perm,
            length=self.best_len,
            history=self.history,
            n_evals=self.evals,
            n_iter=n_iter,
            seconds=time.perf_counter() - self._t0,
            params=params,
        )
