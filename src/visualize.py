"""Figures: city map (Fig. 1 of the project), best tours, convergence, run statistics."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt

from .tsp import TSP, Result

COLORS = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]


def plot_cities(tsp: TSP, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    xs, ys = zip(*tsp.coords)
    ax.scatter(xs, ys, c="red", marker="s", s=40, zorder=3)
    ax.scatter(*tsp.coords[0], c="gold", edgecolors="k", marker="*", s=300, zorder=4, label="Start / end")
    for name, (x, y) in zip(tsp.names, tsp.coords):
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)"); ax.set_title("20 cities of Algeria")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _draw_tour(ax, tsp: TSP, perm, title: str, color: str) -> None:
    route = tsp.route(perm)
    pts = [tsp.coords[i] for i in route]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.2, shrinkA=3, shrinkB=3))
    xs, ys = zip(*tsp.coords)
    ax.scatter(xs, ys, c="red", marker="s", s=22, zorder=3)
    ax.scatter(*tsp.coords[0], c="gold", edgecolors="k", marker="*", s=160, zorder=4)
    for i, (x, y) in enumerate(tsp.coords):
        ax.annotate(tsp.names[i], (x, y), textcoords="offset points", xytext=(3, 3), fontsize=5.5)
    ax.set_title(title, fontsize=9); ax.set_aspect("equal"); ax.grid(alpha=.25)


def plot_tours(tsp: TSP, results: list[Result], path: Path, optimal: float | None = None) -> None:
    n = len(results)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 3.6 * rows))
    axes = axes.flatten() if n > 1 else [axes]
    for ax, r, c in zip(axes, results, COLORS):
        gap = f"  (+{100 * (r.length / optimal - 1):.1f}% vs optimum)" if optimal else ""
        _draw_tour(ax, tsp, r.perm, f"{r.algorithm}: {r.length:.1f} km{gap}", c)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_convergence(results: list[Result], path: Path, optimal: float | None = None) -> None:
    """Best-so-far curve vs number of objective evaluations (same x-axis for every method)."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    # Earlier curves are drawn thicker so that curves sharing a starting tour (same seed)
    # stay visible when they overlap, e.g. Hill climbing / Tabu search at the beginning.
    for k, (r, c) in enumerate(zip(results, COLORS)):
        xs = [h[1] for h in r.history] + [r.n_evals]
        ys = [h[2] for h in r.history] + [r.length]
        ax.step(xs, ys, where="post", label=f"{r.algorithm} ({r.length:.0f} km)",
                color=c, lw=4.0 - 0.55 * k)
    if optimal:
        ax.axhline(optimal, color="k", ls="--", lw=1, label=f"Optimum ({optimal:.0f} km)")
    ax.set_xscale("log"); ax.set_xlabel("Objective-function evaluations (log scale)")
    ax.set_ylabel("Best tour length so far (km)"); ax.set_title("Convergence of the six metaheuristics")
    ax.grid(alpha=.3, which="both"); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_boxplot(all_runs: dict[str, list[Result]], path: Path, optimal: float | None = None) -> None:
    """Final-length distribution per algorithm. The axis is zoomed on the good methods;
    a method far above them (random search) is flagged as off-scale instead of squashing the plot."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels = list(all_runs)
    data = [[r.length for r in runs] for runs in all_runs.values()]
    ax.boxplot(data, tick_labels=labels, showmeans=True)
    if optimal:
        ax.axhline(optimal, color="k", ls="--", lw=1, label=f"Optimum ({optimal:.0f} km)"); ax.legend()

    means = sorted(sum(d) / len(d) for d in data)
    if len(data) > 2 and means[-1] > 1.3 * means[-2]:          # one clear outlier method
        top = 1.15 * max(max(d) for d in data if sum(d) / len(d) != means[-1])
        low = min(min(d) for d in data) * 0.99
        ax.set_ylim(low, top)
        for i, d in enumerate(data, start=1):
            if min(d) > top:
                ax.annotate(f"off-scale\nmean {sum(d) / len(d):.0f} km", (i, top), xytext=(0, -34),
                            textcoords="offset points", ha="center", fontsize=9, color="gray")
    ax.set_ylabel("Final tour length (km)")
    ax.set_title(f"Spread of final results over {len(data[0])} independent runs")
    ax.grid(alpha=.3, axis="y"); plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
