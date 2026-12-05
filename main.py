"""
Projet 3 - Méta-heuristiques : TSP on 20 Algerian cities, starting/ending in Algiers.

Usage
    python main.py                      # all six algorithms, 10 runs each, figures + CSV
    python main.py --runs 3 --only ga sa
    python main.py --exact              # also compute the true optimum (Held-Karp, a few seconds)
    python main.py --no-plots
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics as st
from pathlib import Path

from src import config
from src.exact import held_karp
from src.hill_climbing import hill_climbing
from src.local_search import local_search
from src.random_search import random_search
from src.simulated_annealing import simulated_annealing
from src.tsp import load_tsp

ALGORITHMS = {          # key -> (display name, function)   order = order of the project statement
    "random": ("Random search", random_search),
    "local": ("Local search", local_search),
    "hill": ("Hill climbing", hill_climbing),
    "sa": ("Simulated annealing", simulated_annealing)
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=config.CSV_PATH)
    ap.add_argument("--start", default=config.START_CITY)
    ap.add_argument("--runs", type=int, default=config.N_RUNS, help="independent runs per algorithm")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--only", nargs="+", choices=ALGORITHMS, help="run a subset of algorithms")
    ap.add_argument("--exact", action="store_true", help="compute the true optimum with Held-Karp")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(exist_ok=True)
    tsp = load_tsp(args.csv, args.start)
    print(f"Loaded {tsp.n_cities} cities, start/end = {tsp.names[0]}\n")

    optimal = None
    if args.exact:
        perm, optimal = held_karp(tsp)
        print(f"Exact optimum (Held-Karp): {optimal:.2f} km\n  " + " -> ".join(tsp.route_names(perm)) + "\n")

    keys = args.only or list(ALGORITHMS)
    all_runs, best_runs, summary = {}, [], []

    for key in keys:
        label, fn = ALGORITHMS[key]
        runs = [fn(tsp, random.Random(args.seed + r), **config.PARAMS[key]) for r in range(args.runs)]
        all_runs[label] = runs
        best = min(runs, key=lambda r: r.length)
        best_runs.append(best)

        lens = [r.length for r in runs]
        summary.append(dict(
            algorithm=label, best_km=round(min(lens), 2), mean_km=round(st.mean(lens), 2),
            std_km=round(st.pstdev(lens), 2), worst_km=round(max(lens), 2),
            mean_evals=round(st.mean(r.n_evals for r in runs)),
            mean_seconds=round(st.mean(r.seconds for r in runs), 3),
            gap_best_pct=round(max(0.0, 100 * (min(lens) / optimal - 1)), 2) if optimal else "",
            gap_mean_pct=round(100 * (st.mean(lens) / optimal - 1), 2) if optimal else "",
        ))
        print(f"{label:<22} best {min(lens):8.2f} km | mean {st.mean(lens):8.2f} | "
              f"std {st.pstdev(lens):6.2f} | {st.mean(r.n_evals for r in runs):9.0f} evals | "
              f"{st.mean(r.seconds for r in runs):6.2f} s")

    # ---- save tables --------------------------------------------------------
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    with open(out / "best_routes.txt", "w", encoding="utf-8") as f:
        if optimal:
            f.write(f"{'Optimum (Held-Karp)':<22} {optimal:9.2f} km\n  " + " -> ".join(tsp.route_names(perm)) + "\n\n")
        for r in best_runs:
            f.write(f"{r.algorithm:<22} {r.length:9.2f} km   params={r.params}\n  "
                    + " -> ".join(tsp.route_names(r.perm)) + "\n\n")

    print("\nBest tour overall:")
    champ = min(best_runs, key=lambda r: r.length)
    print(f"  [{champ.algorithm}] {champ.length:.2f} km\n  " + " -> ".join(tsp.route_names(champ.perm)))

    # ---- figures ------------------------------------------------------------
    if not args.no_plots:
        from src import visualize as viz
        viz.plot_cities(tsp, out / "cities.png")
        viz.plot_tours(tsp, best_runs, out / "tours.png", optimal)
        viz.plot_convergence(best_runs, out / "convergence.png", optimal)
        if args.runs > 1:
            viz.plot_boxplot(all_runs, out / "boxplot.png", optimal)
        print(f"\nFiles written to {out}/")


if __name__ == "__main__":
    main()
