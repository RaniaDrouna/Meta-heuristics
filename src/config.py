"""All tunable parameters in one place ."""

START_CITY = "Algiers"
CSV_PATH = "data/algeria_20_cities_xy.csv"
N_RUNS = 10          # independent runs per algorithm (stochastic methods => report statistics)
SEED = 42

# Neighbourhood shared by ALL single-solution methods so that the comparison is fair.
#   "2opt" : Lin-Kernighan 2-edge exchange (reverse a sub-path)  <- chapter 4.2, Figures 3-4
#   "swap" : exchange two cities                                  <- chapter 4.2, worked example
NEIGHBORHOOD = "2opt"

PARAMS = {
    # chapter 4.1 - fixed number of iterations, as required by the project statement
    "random": dict(n_iter=100_000),

    # chapter 4.2 - generic local search; sample_size=None -> total neighbourhood (chapter example)
    "local": dict(n_iter=1000, neighborhood=NEIGHBORHOOD, sample_size=30),

    # chapter 4.3 - steepest-ascent hill climbing, stops at the first local optimum
    "hill": dict(neighborhood=NEIGHBORHOOD, restarts=1),

    # chapter 4.4 - T0 deduced from p0, geometric cooling T <- alpha*T, alpha in [0.9, 0.9995]
    "sa": dict(neighborhood=NEIGHBORHOOD, p0=0.8, alpha=0.995, t_min=0.1, iters_per_temp=30),

}
