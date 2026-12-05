# Projet 3 – Méta-heuristiques : TSP on 20 Algerian cities

> *Fondements de l'Intelligence Artificielle*, 3rd-year AI Engineering, USTHB
> Based on **Chapter 3 – Les Méta-heuristiques** (Prof. S. Larabi) and the **Projet 3** statement.

Starting from **Algiers**, visit the 20 cities of `algeria_20_cities_xy.csv` exactly once and come
back to Algiers while travelling as few kilometres as possible (Travelling Salesman Problem).
Six methods from the chapter are implemented and compared:

| # | Method (project statement) | Chapter section | File |
|---|---|---|---|
| 1 | Random search | §4.1 | `src/random_search.py` |
| 2 | Local search | §4.2 | `src/local_search.py` |
| 3 | Hill climbing | §4.3 | `src/hill_climbing.py` |
| 4 | Simulated annealing | §4.4 | `src/simulated_annealing.py` |
| 5 | Tabu search | §4.5 | `src/tabu_search.py` |
| 6 | Genetic algorithm | §5.1 | `src/genetic_algorithm.py` |

**Headline result** (10 runs per method, `python main.py --exact`): the true optimum is
**2329.15 km**; simulated annealing, tabu search, genetic algorithm and local search each found it at
least once, and every method except random search finished within 1–2 % of it on average
(details in [section 7](#7-results)).

---

## Table of contents

1. [File structure](#1-file-structure)
2. [Installation and usage](#2-installation-and-usage)
3. [Problem formulation and how it maps to the chapter](#3-problem-formulation-and-how-it-maps-to-the-chapter)
4. [The six algorithms](#4-the-six-algorithms)
5. [Where each method sits in the chapter's classification](#5-where-each-method-sits-in-the-chapters-classification)
6. [Parameters](#6-parameters)
7. [Results](#7-results)
8. [Extra experiments](#8-extra-experiments)
9. [Notes on the chapter (things to be careful about)](#9-notes-on-the-chapter-things-to-be-careful-about)
10. [Assumptions and limitations](#10-assumptions-and-limitations)
11. [Ideas to go further](#11-ideas-to-go-further)
12. [References](#12-references)

---

## 1. File structure

```
tsp_algeria/
├── README.md                     ← this file
├── requirements.txt              ← numpy, matplotlib
├── main.py                       ← entry point: runs the algorithms, prints a table, saves figures
│
├── data/
│   └── algeria_20_cities_xy.csv  ← city, lat, lon, x_km, y_km (provided)
│
├── src/
│   ├── __init__.py
│   ├── config.py                 ← ALL parameters in one place (seed, runs, per-algorithm settings)
│   ├── tsp.py                    ← problem: loading, distance matrix, objective function,
│   │                               Result container, Tracker (evaluation counter + best-so-far curve)
│   ├── neighborhoods.py          ← swap and 2-opt moves, total / random neighbourhood generation
│   ├── random_search.py          ← 1. Random search
│   ├── local_search.py           ← 2. Local search (generic Generate / Select framework)
│   ├── hill_climbing.py          ← 3. Hill climbing (steepest ascent)
│   ├── simulated_annealing.py    ← 4. Simulated annealing
│   ├── tabu_search.py            ← 5. Tabu search
│   ├── genetic_algorithm.py      ← 6. Genetic algorithm (selection, order crossover, mutation)
│   ├── exact.py                  ← OPTIONAL Held-Karp exact solver, used only as a yardstick
│   └── visualize.py              ← figures
│
└── results/                      ← produced by main.py (a run is already included)
    ├── cities.png                ← map of the 20 cities (Figure 1 of the project statement)
    ├── tours.png                 ← best tour of each method
    ├── convergence.png           ← best-so-far length vs number of evaluations
    ├── boxplot.png               ← spread of final lengths over the independent runs
    ├── summary.csv               ← best / mean / std / worst / evaluations / time / gap to optimum
    └── best_routes.txt           ← city-by-city route of each method's best tour
```

Design choice: every algorithm is a single function `fn(tsp, rng, **params) -> Result`, so adding a
new method means adding one file and one line in `main.py` and `config.py`.

---

## 2. Installation and usage

```bash
pip install -r requirements.txt          # numpy + matplotlib, Python >= 3.10

python main.py                           # 6 algorithms × 10 runs, figures + CSV in results/
python main.py --exact                   # also computes the true optimum (Held-Karp, a couple of seconds, ~100 MB RAM)
python main.py --runs 30 --seed 7        # more runs / different seed
python main.py --only sa tabu ga         # subset of: random local hill sa tabu ga
python main.py --no-plots                # table only
python main.py --help
```

The default run takes roughly 10–15 seconds on a laptop (Held-Karp adds ~2 s). Everything is seeded: run *r* of any algorithm uses
`random.Random(seed + r)`, so results are reproducible.

---

## 3. Problem formulation and how it maps to the chapter

Chapter §3.1 lists the building blocks of any metaheuristic. This is how each one is instantiated here.

| Chapter building block | In this project | Where |
|---|---|---|
| **Représentation des solutions** (vector, permutation…) | A **permutation of the 19 non-start cities**. Algiers is fixed at index 0 and is not stored; the full route is `[0] + perm + [0]`. | `tsp.py` |
| **Fonction objectif** | Total length of the closed tour, with Euclidean distance on the `x_km, y_km` columns. **Minimised.** | `TSP.length()` |
| **Opérateurs de recherche** (mutation, croisement, perturbation, déplacement local) | `swap` and `2opt` neighbourhood moves (local methods); order crossover + inversion mutation (GA). | `neighborhoods.py`, `genetic_algorithm.py` |
| **Mécanisme d'acceptation** | Accept only improvements (local search, hill climbing); probabilistic `exp(-ΔE/T)` (annealing); best non-tabu neighbour (tabu); fitness-based selection (GA). | each algorithm file |
| **Critère d'arrêt** | Fixed iterations (random, local, tabu); local optimum reached (hill climbing); temperature below `T_min` (annealing); generations or stagnation (GA). | each algorithm file |

**Why a metaheuristic at all?** The chapter's motivating example (§2) shows `N!` growth. With the start
city fixed there are 19! ≈ 1.2 × 10¹⁷ possible tours (half of that if we identify a tour and its
reverse). At one microsecond per tour that is about **3 850 years** of exhaustive search (the
chapter's table gives 77 146 years for 20!). Metaheuristics trade the guarantee of optimality for
good tours in a fraction of a second.

**Neighbourhood size.** Chapter §4.2 counts 9+8+…+1 = 45 swaps for 10 cities. With 19 free cities the
total neighbourhood has 19·18/2 = **171** neighbours for both `swap` and `2opt`.

**Two neighbourhoods, both from the chapter.**
- `swap(Vi, Vj)`: the worked example of §4.2.
- `2opt(i, j)`: the Lin–Kernighan 2-edge exchange of §4.2, Figures 3–4. Reversing the sub-path
  `perm[i..j]` removes edges `(a,b)` and `(c,d)` and adds `(a,c)` and `(b,d)`; the gain is
  `d(a,c) + d(b,d) − d(a,b) − d(c,d)`, exactly the formula quoted in the chapter.

The default is **`2opt` for every single-solution method** so that they are compared on equal terms
(section 8 shows how much the choice matters). Switch with `NEIGHBORHOOD = "swap"` in `config.py`.

---

## 4. The six algorithms

### 4.1 Random search (chapter §4.1)

```
Best ← random solution
repeat n_iter times: S ← random solution ; if length(S) < length(Best): Best ← S
```
Direct translation of the chapter's pseudocode (quality = −length). It is "the extreme case of
exploration": no memory, no neighbourhood, no exploitation. The project statement asks to fix the
iteration count: **100 000** here. It serves as the baseline: with 19! tours, even 100 000 random draws
only reach ~3 500–3 800 km, 50 % above the optimum.

### 4.2 Local search (chapter §4.2)

The chapter gives a **generic framework**:
```
repeat:  Generate(C(s_t))  →  s_{t+1} = Select(C(s_t))  →  t = t + 1
until stopping criterion ; return best solution found
```
Instantiation:
- **Generate**: a random *sample* of `sample_size = 30` of the 171 moves – the "voisinage partiel" case
  mentioned in the pseudocode. With `sample_size=None` the whole neighbourhood is generated,
  which reproduces the chapter's own example (all swaps, 1 000 iterations, Figure 6).
- **Select**: the best candidate in the sample, adopted only if it improves the current tour.
- **Stop**: 1 000 iterations.

### 4.3 Hill climbing (chapter §4.3)

```
nc ← s ; look at ALL neighbours ; if the best one n' is better than nc: nc ← n' else STOP
```
Steepest ascent, minimising length. It stops at the first **local optimum**, which is exactly the
limitation illustrated by Figure 7 of the chapter: the result depends on the start. A `restarts`
parameter (random-restart hill climbing) is already implemented and defaults to 1.

> **Relation with §4.2.** In the chapter, hill climbing is the simplest instance of the local-search
> framework. With `sample_size=None` the two programs follow the same path; I checked this with the `swap`
> neighbourhood: identical mean length over 20 runs. The project lists them as two items, so they are configured differently:
> local search = budget-driven with a partial neighbourhood, hill climbing = total neighbourhood and
> stop at the first local optimum.

### 4.4 Simulated annealing (chapter §4.4)

Hill climbing that sometimes accepts a **worse** neighbour with probability `exp(−ΔE/T)`; `T` starts high
(exploration) and decreases (exploitation). Parameters follow the chapter's section *"Comment initialiser T ?"*:

1. Draw `m = 200` random neighbours and average the positive deltas → `mean_ΔE`.
2. Choose an initial acceptance probability `p0 = 0.8` and deduce `T0 = −mean_ΔE / ln(p0)`.
3. Geometric cooling `T ← α·T` with `α = 0.995` (the chapter's range is [0.9, 0.9995]).
4. Stop when `T < T_min = 0.1`.

At each temperature `iters_per_temp = 30` random neighbours are tried (a "plateau"). The best tour ever
visited is also kept, since annealing itself has no memory (a drawback the chapter mentions) and may
finish slightly above the best tour it saw.

### 4.5 Tabu search (chapter §4.5)

Local search **with memory**. Each iteration moves to the **best admissible neighbour even if it is worse
than the current tour** (this is how it leaves a local optimum), and the move is then recorded in a
tabu list of the last `k = tenure = 15` moves so the search cannot immediately come back. This follows the
chapter's pseudocode line by line:

```
N(S) ← neighbours of S without tabu moves      →  `if is_tabu and L >= best_len: continue`
S' ← best admissible neighbour                 →  `best_nb`
S ← S' ; if f(S) < f(Best): Best ← S           →  `tr.update(...)`
update TabuList (add move, drop the oldest)    →  `deque(maxlen=tenure)`
```
Details the chapter leaves open: the stored attribute is the unordered pair of cities involved in
the move, and Glover's **aspiration criterion** is used (a tabu move is allowed if it beats the best tour
found so far).

### 4.6 Genetic algorithm (chapter §5.1)

| Chapter phase | Implementation |
|---|---|
| Initialisation: N random chromosomes | 100 random permutations |
| Evaluation | tour length; fitness `1/(1+F)` as in the chapter's example |
| Selection: roulette, tournament, rank, random | all four implemented (`selection=`); **tournament (k=3)** is the default |
| Reproduction: crossover with probability `pc` | **Order Crossover (OX)**, `pc = 0.9` |
| Reproduction: mutation | inversion of a sub-path (or swap), `pm = 0.2` |
| Loop until the end / no evolution | 500 generations max, stop after 150 without improvement |

Vocabulary: *individual = chromosome* = permutation of the 19 cities; *gene* = one city; *locus* = its
position in the permutation.

Two adaptations are needed for the TSP:
- **Crossover.** The chapter's example (cut points on strings like `24748552`, for the 8-queens
  problem) would duplicate or lose cities in a permutation. OX copies a slice of parent 1 and fills the
  rest in the order the cities appear in parent 2, so every child is a valid tour.
- **Elitism** (the 2 best individuals are copied unchanged), which the chapter does not mention but
  guarantees the best tour is never lost.

---

## 5. Where each method sits in the chapter's classification

Chapter §3.2–3.3 classifies metaheuristics by several criteria. Here is the project's six methods in that grid.

| Method | Single solution / population | Memory | Deterministic / stochastic | Mainly… |
|---|---|---|---|---|
| Random search | single | none | stochastic | exploration (extreme) |
| Local search | single | none | stochastic here (random sample); deterministic with `sample_size=None` | exploitation |
| Hill climbing | single | none | deterministic *given the start* | exploitation |
| Simulated annealing | single | none (we only keep the best) | stochastic | exploration → exploitation as T drops |
| Tabu search | single | **short-term** (tabu list) | deterministic given the start | balanced: diversification forced by the list |
| Genetic algorithm | **population** | implicit (the population) | stochastic | exploration-oriented |

All methods except the GA are *trajectory-based*; all are *iterative* (none is greedy-constructive).
The **exploration / exploitation** trade-off of §3.3 explains the results below.

---

## 6. Parameters

All in `src/config.py`.

| Parameter | Default | Meaning / chapter link |
|---|---|---|
| `START_CITY` | `Algiers` | Depot (the statement says *Alger*) |
| `N_RUNS` | 10 | Independent runs per method (stochastic methods give different results each time, §3.2.c) |
| `SEED` | 42 | Run *r* uses `seed + r` |
| `NEIGHBORHOOD` | `2opt` | `2opt` (Lin–Kernighan, Fig. 3) or `swap` (worked example) |
| random: `n_iter` | 100 000 | Fixed budget required by the statement |
| local: `n_iter`, `sample_size` | 1 000, 30 | `None` = total neighbourhood (171 moves) |
| hill: `restarts` | 1 | >1 = random-restart hill climbing |
| sa: `p0`, `alpha`, `t_min`, `iters_per_temp` | 0.8, 0.995, 0.1, 30 | `T0` deduced from `p0`; `α ∈ [0.9, 0.9995]` |
| tabu: `n_iter`, `tenure` | 500, 15 | `tenure` is the chapter's `k` |
| ga: `pop_size`, `generations`, `pc`, `pm`, `selection`, `elite`, `patience` | 100, 500, 0.9, 0.2, tournament, 2, 150 | |

---

## 7. Results

Default run (`python main.py --exact`, 10 runs per method, seed 42). Distances are in km.
"Evals" is the number of tour-length computations: a hardware-independent cost measure.
Every run took well under a second in my environment (pure Python).

**True optimum (Held-Karp): 2329.15 km**

| Method | Best | Mean | Std | Worst | Gap best | Gap mean | Evals (mean) |
|---|---|---|---|---|---|---|---|
| Random search | 3508.13 | 3650.53 | 98.75 | 3780.55 | +50.6 % | +56.7 % | 100 001 |
| Local search | **2329.15** | 2371.41 | 25.89 | 2430.76 | 0.0 % | +1.8 % | 30 001 |
| Hill climbing | 2347.61 | 2355.09 | 9.16 | 2366.64 | +0.8 % | +1.1 % | 2 959 |
| Simulated annealing | **2329.15** | **2338.38** | 9.23 | 2347.61 | 0.0 % | **+0.4 %** | 55 405 |
| Tabu search | **2329.15** | 2342.10 | 14.46 | 2366.20 | 0.0 % | +0.6 % | 85 501 |
| Genetic algorithm | **2329.15** | 2352.83 | 13.65 | 2380.83 | 0.0 % | +1.0 % | 23 300 |

**Best tour (2329.15 km):**
Algiers → Tizi Ouzou → Bordj Bou Arréridj → Sétif → Béjaïa → Jijel → Skikda → Annaba → Constantine →
Batna → Biskra → El Oued → Mascara → Sidi Bel Abbès → Tlemcen → Oran → Mostaganem → Chlef → Médéa →
Blida → Algiers

Figures in `results/`: `tours.png`, `convergence.png`, `boxplot.png`.

![tours](results/tours.png)
![convergence](results/convergence.png)
![boxplot](results/boxplot.png)

### How to read these results (linking to the chapter)

- **Random search is the pure-exploration baseline.** 100 000 evaluations, 50 %+ above the optimum:
  with 19! tours, blind sampling is hopeless. The convergence plot shows it improving only in rare
  jumps.
- **Hill climbing is by far the cheapest** (~3 000 evaluations) and already within ~1 % of the optimum,
  but it always stops on a local optimum (Figure 7 of the chapter). In its best run the tour visits
  El Oued between Batna and Biskra and gets stuck 0.8 % above the optimum, because getting out of this
  configuration requires a temporarily worse move.
- **Local search with a partial neighbourhood** varies more from run to run (std 25.9): a sample of 30
  moves out of 171 is a noisier, less exploitative version of hill climbing.
- **Simulated annealing** has the best mean and the smallest spread among the methods that reach the
  optimum: accepting worse tours at high T avoids the traps that stop hill climbing. Its price is
  about 19× more evaluations than hill climbing.
- **Tabu search** also escapes the local optima thanks to its tabu list. It is the most expensive here
  (500 iterations × 171 neighbours) but very reliable.
- **The genetic algorithm** needs the fewest evaluations of the methods that find the optimum
  (≈ 23 000) but its mean is a little behind SA and tabu. A population keeps diversity (exploration)
  but refines the final solution slowly: a classic improvement is to combine it with a local search
  (*memetic algorithm*, see section 11).
- **Structure of the instance.** The optimal tour contains one huge edge: **El Oued → Mascara, 645.8 km,
  28 % of the total length**. El Oued is a far-away outlier, so every good method has to find the
  right place to "plug" it into the tour; most of the gap between methods comes from this decision.
- **Caution on "best" columns.** Taking the best of 10 runs flatters stochastic methods (several of them
  hit the optimum); the **mean and std** are the more honest figures to compare.

---

## 8. Extra experiments

These were obtained with the same code (20–30 independent runs each, seeds different from the default
run, so the numbers are close to but not identical to the table of section 7). Mean final length in km
(optimum = 2329.15).

**Neighbourhood: `swap` vs `2opt`** (20 runs)

| Method | `swap` | `2opt` |
|---|---|---|
| Hill climbing | 2737.4 | 2362.5 |
| Simulated annealing | 2396.1 | 2341.1 |
| Tabu search (tenure 10 / 15, 30 runs) | 2497.6 / 2501.4 | 2344.9 / 2344.9 |

The choice of neighbourhood matters more than the choice of metaheuristic: `swap` changes up to 4 edges
and tends to break good structure, whereas `2opt` (the Lin–Kernighan move from the chapter's
reference paper) only changes 2 edges. With `sample_size=None` and `swap`, local search reproduces
hill climbing exactly (both 2737.4).

**Tabu tenure `k`** (30 runs)

| tenure | 5 | 10 | 15 | 20 | 30 |
|---|---|---|---|---|---|
| `swap` | 2630.0 | 2497.6 | 2501.4 | 2464.3 | 2407.6 |
| `2opt` | 2356.2 | 2344.9 | 2344.9 | 2341.5 | 2342.1 |

Too short a list (k = 5) lets the search cycle back; with `2opt` anything between 10 and 30 works.

**GA selection method** (20 runs, mean length): tournament 2355.4, rank 2348.7, roulette 2398.0,
random 2779.8.
Roulette wheel with fitness `1/(1+F)` is weaker than tournament because all tour lengths are of the
same order of magnitude, so the fitness values are almost equal and selection pressure is small;
random selection (no pressure at all) confirms that selection is what drives the GA.

**Random-restart hill climbing**: `hill: restarts=20` with `2opt` gives mean 2333.8 and reaches the
optimum in 15 of 20 runs (vs 1 of 20 with a single start): the simplest way to apply the chapter's
remark that hill climbing depends on its starting point.

---

## 9. Notes on the chapter (things to be careful about)

While implementing the algorithms I noticed a few spots where the course text, taken literally, cannot be
coded as is. This is how they were handled (worth mentioning in the report).

1. **Sign in the simulated-annealing acceptance test.** The chapter defines `ΔE = E_n' − E_n` (gain
   when maximising) and, when `ΔE ≤ 0`, accepts if `exp(−ΔE/T) ≥ r`. With that sign the exponential is
   ≥ 1 and every worse move would be accepted. The intended rule is `exp(−Δ/T)` with `Δ = cost(n') − cost(n) > 0`
   (cost increase), which is what the code does.
2. **Cooling law.** `T_k = α·T_{k+1}` is written backwards; the code uses `T ← α·T` with `α ∈ [0.9, 0.9995]`.
   The example schedule `[2⁰, 2⁻¹, …, 2⁻⁹⁹]` is `α = 0.5` and cools far too fast for this problem.
3. **Maximise vs minimise.** Hill climbing is stated for maximising `F(n)`, tabu search for minimising `f`.
   Everything here **minimises the tour length** (equivalently, quality = −length).
4. **Tabu list contents.** The text says it stores *visited solutions*, whereas the pseudocode stores
   *moves*. The code follows the pseudocode (moves), which is the usual and far cheaper approach.
   The text also says `k` is "chosen randomly"; here it is a parameter (dynamic random tenure is
   listed in section 11).
5. **Crossover for permutations.** Cut-point crossover (8-queens example) is not valid for the TSP; order
   crossover is used instead.
6. **Local search vs hill climbing.** See the remark in section 4.3.

---

## 10. Assumptions and limitations

- **Euclidean distance** on the provided `x_km, y_km` projection; real road distances in Algeria are
  longer and the road network is not a straight-line graph, so the optimum here is an optimum for the
  *model*, not for an actual driver.
- Distances are symmetric and there is one vehicle, with no time windows, capacities or fuel model; "less
  fuel" is modelled as "less distance".
- Parameters were chosen from the chapter's recommendations plus a small sensitivity check
  (section 8), not by exhaustive tuning.
- Fitness is recomputed from scratch for every neighbour (O(n)). For 20 cities it is instantaneous;
  incremental evaluation is the first thing to add for larger instances (section 11).
- The Held-Karp solver (`exact.py`) is only practical up to about 20–22 cities; it is a yardstick, not
  one of the six required methods.

---

## 11. Ideas to go further

*Quick wins*
1. **Statistics and significance**: more runs (30+), a Wilcoxon or Mann–Whitney test between methods.
2. **Fair-budget comparison**: give every method the same number of evaluations and compare.
3. **Parameter study**: heat map of SA `(α, p0)`, GA `(pop_size, pm)`; the chapter itself notes that
   annealing is "sensible aux paramètres".
4. **Dynamic tabu tenure** drawn randomly in `[a, b]` (as the chapter says `k` is random) and an
   *aspiration + long-term memory* (frequency counters) for diversification (Glover's Part I).

*Algorithmic extensions*
5. **Iterated Local Search (ILS)**, **Or-opt / 3-opt** (Figure 5 of the chapter), and full **Lin–Kernighan**.
6. **Memetic algorithm**: GA + 2-opt on each child.
7. **Adaptive / reheating SA**, other cooling schedules (linear, logarithmic) and the acceptance rate plotted against T.
8. **Ant Colony Optimization and PSO** (mentioned in §3.1 of the chapter but not required by the project).

*Making it more realistic / impressive*
9. **Real road distances** (OSRM / a distance matrix API) instead of straight-line distances, and
   the true lat/lon on a map (folium / cartopy).
10. **Animated visualisation** of a search (tour improving frame by frame, temperature curve for SA, tabu list size).
11. **Scale-up**: larger instances (TSPLIB `berlin52`, `eil76`, `kroA100`) with incremental O(1) delta evaluation,
    neighbour lists and NumPy/Numba, and compare with known optima.
12. **Interactive dashboard** (Streamlit): pick the algorithm and parameters, see tour and convergence live.
13. **Multi-objective / constrained variants**: time windows, several vehicles (VRP), fuel consumption that depends on terrain/road type; minimise distance and time together (NSGA-II).
14. **Hyper-parameter auto-tuning** (random search over the configs, or irace/Optuna) – using a metaheuristic to tune metaheuristics.

---

## 12. References

References cited in the chapter and used here:

- S. Lin and B. W. Kernighan, *An Effective Heuristic Algorithm for the Traveling-Salesman Problem*, Operations Research 21(2), 1973: 2-edge exchange.
- M. Minsky, *Steps Toward Artificial Intelligence*, Proc. IRE, 1961: hill climbing.
- S. Kirkpatrick, C. D. Gelatt, M. P. Vecchi, *Optimization by Simulated Annealing*, Science 220(4598), 1983.
- F. Glover, *Tabu Search – Part I*, ORSA Journal on Computing 1(3), 1989.
- J. H. Holland, *Adaptation in Natural and Artificial Systems*, University of Michigan Press, 1975.
- D. Hermawanto, *Genetic algorithm for solving mathematical equality problem* (arXiv:1308.4675): the selection example of the chapter.
- M. Held and R. M. Karp, *A Dynamic Programming Approach to Sequencing Problems*, 1962: exact solver used as a yardstick.