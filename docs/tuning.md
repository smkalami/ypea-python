# Tuning algorithm settings

The defaults come from each algorithm's paper or the standard literature. They are a good start, but the best settings depend on your problems and budget. *Tuning* searches for better settings by running the algorithm many times on training problems. `ypea.tuning` offers two tools:

- `tune`: iterated racing, the method of the irace package. It spends most of the budget on promising settings and drops poor ones early.
- `sweep`: a grid, a list or random settings, each run on every problem as a normal [experiment](guide/experiments.md) with the full report.

The statistical tests need SciPy (`pip install "ypea[stats]"`).

## When to tune

Tune when you will solve many similar problems, when a paper compares algorithms and each should have a fair chance, or when the defaults clearly struggle. Never tune on the problems you report results for: the settings fit those problems, so the results look better than they are.

## How racing works

A race runs several settings on a stream of instances, each instance being one problem with one seed shared by all settings. On each instance the results are ranked: smallest error first (or best objective value without a known optimum), and infeasible results last. After `first_test` instances (5 by default), a Friedman test checks whether the average ranks of the settings differ more than chance would explain. If they do, a post hoc test (Holm corrected) drops the settings that are clearly worse than the best. See [Statistical tests](guide/experiments.md#statistical-tests) for these tests. The race goes on, one instance at a time, until few settings are left or its share of the budget is used.

Iterated racing repeats this. The first race starts from random settings. The survivors (elites) keep their results and go on to the next race, together with new settings drawn near them, closer each iteration. Tuning ends when the budget is used.

```mermaid
%%{init: {"flowchart": {"curve": "monotoneY"}}}%%
flowchart TB
    D("draw settings<br>from the space") --> R("race: run every setting<br>on the next instance")
    R --> F{"Friedman test<br>after first_test instances"}
    F -- "clearly worse" --> X("drop")
    F -- "race goes on" --> R
    F -- "race over" --> E("elites")
    E -- "budget left" --> N("draw new settings<br>near the elites")
    N --> R
    E -- "budget used" --> B("best setting")
```

## Example

This example tunes every setting of DE on four shifted and rotated classic functions in 10 dimensions (see [Benchmarks](guide/benchmarks.md#shift-and-rotation)). `budget=2000` allows 2000 runs in total, each with at most 20 000 evaluations (calls of the objective function). With 4 worker processes it takes one to two minutes. The `if __name__ == "__main__":` line is needed for worker processes on Windows and macOS:

```python
import ypea
from ypea.benchmarks import problem
from ypea.tuning import tune

if __name__ == "__main__":
    train = []
    for name in ["rastrigin", "ellipsoid", "rosenbrock", "ackley"]:
        train.append(problem(name, 10, shift=True, rotate=True, seed=1))

    result = tune(
        ypea.DE,
        train,
        budget=2000,
        max_nfe_per_run=20_000,
        n_jobs=4,
        seed=0,
        output="results/tune-de",
    )
    print(result.best)
    first = result.history[0]
    print(first["settings"], first["instances"], first["runs"], first["survivors"])

    de = result.algorithm(max_nfe=20_000)  # the tuned algorithm, ready to use
```

```text
{'pop_size': 52, 'base_vector': 'best', 'diff_vectors_count': 1, 'crossover_method': 'exp', 'crossover_prob': 0.83, 'beta_min': 0.4706, 'beta_max': 0.5726}
83 6 484 55
```

The first line is the best setting found. The second describes the first race: 83 random settings ran on 6 instances (484 runs, because settings were dropped along the way), and 55 survived. `result.runs` is the number of runs used in total, and `result.elites` holds the surviving settings of the last race, best first.

`budget` counts runs, not evaluations. With `output`, every run is saved, and the same call resumes an interrupted tuning. A changed model or data is recognized and runs again, as in an experiment. The result depends only on `seed`, not on `n_jobs`.

### Choosing what to tune

`ypea.tuning.space(ypea.DE)` shows the built-in *space*, the settings that `tune` varies: the type, typical range and valid range of each setting, and in `.fixed` the settings left out and why. Fix settings with `fixed`, or pass your own space. This example tunes only three settings of DE, with `beta_min` and `beta_max` fixed, in a budget of 1000 runs of 10 000 evaluations each (the default `max_nfe_per_run`). `log=True` samples the population size on a log scale, so small values are tried as often as large ones:

```python
import ypea
from ypea.benchmarks import problem
from ypea.tuning import Space, categorical, integer, real, tune

train = []
for name in ["rastrigin", "ellipsoid", "rosenbrock", "ackley"]:
    train.append(problem(name, 10, shift=True, rotate=True, seed=1))

space = Space({
    "crossover_prob": real(0.5, 1.0),
    "pop_size": integer(20, 200, log=True),
    "base_vector": categorical("rand", "best"),
})
fixed = {"beta_min": 0.3, "beta_max": 0.7}
result = tune(ypea.DE, train, budget=1000, space=space, fixed=fixed)
print(result.summary())
```

```text
Tuning DE
  best setting: {'crossover_prob': 0.6515, 'pop_size': 46, 'base_vector': 'best'}
  runs used: 991 of 1000
  (the rest is too few for one more race step, which runs every remaining setting once)
```

The summary gives the best setting and the runs used. The budget is an upper limit: each race step runs every remaining setting on one more instance, so a few runs too few for a whole step stay unused.

Fewer tuned settings need a smaller budget. When the budget is too small, tuning stops early with a warning, and `result.runs` shows how many runs it used.

## Sweeps

A sweep runs every setting on every problem `runs` times and returns an experiment [`Report`](guide/experiments.md#reports), with the same tables and tests. This example first runs a grid of 3 crossover probabilities and 2 population sizes (6 settings) and prints the mean errors, then 20 random settings from the built-in space, labeled "DE 1" to "DE 20", and saves their table:

```python
import ypea
from ypea.benchmarks import problem
from ypea.tuning import sweep

if __name__ == "__main__":
    train = []
    for name in ["rastrigin", "ellipsoid", "rosenbrock", "ackley"]:
        train.append(problem(name, 10, shift=True, rotate=True, seed=1))

    grid = {
        "crossover_prob": [0.1, 0.5, 0.9],
        "pop_size": [20, 50],
    }
    report = sweep(
        ypea.DE,
        grid,
        train,
        runs=10,
        max_nfe=20_000,
        n_jobs=4,
    )
    print(report.table(stats=["mean"], test=None))

    # None: random settings from the built-in space
    report = sweep(
        ypea.DE,
        None,
        train,
        n=20,
        runs=5,
        max_nfe=20_000,
        n_jobs=4,
    )
    table = report.table()
    table.to_markdown("sweep.md")
```

```text
| Problem | Statistic | DE(crossover_prob=0.1, pop_size=20) | DE(crossover_prob=0.1, pop_size=50) | DE(crossover_prob=0.5, pop_size=20) | DE(crossover_prob=0.5, pop_size=50) | DE(crossover_prob=0.9, pop_size=20) | DE(crossover_prob=0.9, pop_size=50) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| rastrigin_d10_shifted_rotated_s1 | Mean | 1.744e+01 | 2.306e+01 | 2.590e+01 | 3.466e+01 | **1.562e+01** | 3.215e+01 |
| ellipsoid_d10_shifted_rotated_s1 | Mean | 2.275e+06 | 3.730e+06 | 1.260e+06 | 4.167e+06 | 8.356e+05 | **1.255e+03** |
| rosenbrock_d10_shifted_rotated_s1 | Mean | 8.834e+01 | 3.318e+01 | 7.838e+00 | 3.642e+01 | 2.601e+02 | **5.641e+00** |
| ackley_d10_shifted_rotated_s1 | Mean | 3.060e-05 | 1.038e-01 | **1.021e-14** | 1.190e-07 | 2.059e-01 | 1.385e-07 |
| Friedman | Avg. rank | 3.75 | 4.00 | **2.50** | 4.50 | 3.75 | **2.50** |
|  | Holm APV | 1 | 1 | control | 0.653 | 1 | 1 |

Friedman test on the mean error over 4 problems: chi2 = 3.857, p = 0.57. Iman and Davenport: F = 0.7168, p = 0.621. Post hoc z test against DE(crossover_prob=0.5, pop_size=20) with Holm adjusted p values (Derrac et al. 2011).
With 4 problems, the p values of the Friedman test are rough: use about 10 problems or more for a ranking.
```

No setting wins on every function, and the Friedman p value of 0.57 shows no significant difference between the six on these four problems.

A sweep is easier to explain than a race and shows how each setting behaves, but it needs many more runs for the same coverage.

## Reporting tuned settings fairly

1. Tune and test on different instances: other shift and rotation seeds (for example `seed=1` to tune and `seed=2` to test), other dimensions or other functions. With CEC suites, tune on one suite and test on another.

2. Give every algorithm in a comparison the same tuning budget and `max_nfe_per_run`, and tune them all or none.

3. Report the setup: the space, the budget, `max_nfe_per_run`, the tuning instances, the seed and the ypea version. The `output` folder holds `tune.json` with the result and the history of every iteration.

4. Report the tuned values next to the defaults, with test results for both.

## References

M. Lopez-Ibanez, J. Dubois-Lacoste, L. Perez Caceres, M. Birattari and T. Stutzle (2016). The irace package: Iterated racing for automatic algorithm configuration. Operations Research Perspectives 3, 43 to 58.

M. Birattari, T. Stutzle, L. Paquete and K. Varrentrapp (2002). A racing algorithm for configuring metaheuristics. Proceedings of GECCO 2002, 11 to 18.
