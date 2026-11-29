# Tuning algorithm settings

The defaults come from each algorithm's paper or the standard literature. They are a good start, but the best settings depend on your problems and budget. `ypea.tuning` offers two tools:

- `tune`: iterated racing, the method of irace. It spends most of the budget on promising settings and drops poor ones early.
- `sweep`: a grid, a list or random settings, each run on every problem as a normal experiment with the full report.

The statistical tests need SciPy (`pip install "ypea[stats]"`).

## When to tune

Tune when you will solve many similar problems, when a paper compares algorithms and each should have a fair chance, or when the defaults clearly struggle. Never tune on the problems you report results for: the settings fit those problems, so the results look better than they are.

## How racing works

A race runs several settings on a stream of instances, each instance being one problem with one seed shared by all settings. On each instance the results are ranked: smallest error first (or best objective value without a known optimum), and infeasible results last. After `first_test` instances (5 by default), a Friedman test with a Holm-corrected post hoc test drops the settings that are clearly worse than the best. The race goes on, one instance at a time, until few settings are left or its share of the budget is used.

Iterated racing repeats this. The first race starts from random settings. The survivors (elites) keep their results and go on to the next race, together with new settings drawn near them, closer each iteration. Tuning ends when the budget is used.

```mermaid
flowchart TB
    D["draw settings<br>from the space"] --> R["race on instances<br>(problem, seed)"]
    R --> F{"Friedman test<br>after first_test<br>instances"}
    F -- "clearly worse" --> X["drop"]
    F -- "still in" --> R
    R --> E["elites"]
    E --> N["draw new settings<br>near the elites"]
    N --> R
    E --> B["best setting<br>when the budget is used"]
```

## Example

```python
import ypea
from ypea.benchmarks import problem
from ypea.tuning import tune

# tune on shifted and rotated classic functions in 10 dimensions
train = [problem(name, 10, shift=True, rotate=True, seed=1)
         for name in ("rastrigin", "ellipsoid", "rosenbrock", "ackley")]

result = tune(ypea.DE, train, budget=2000, max_nfe_per_run=20_000, n_jobs=4,
              seed=0, output="results/tune-de")
print(result.best)        # for example {"crossover_prob": 0.87, "pop_size": 42, ...}
print(result.history[0])  # settings, instances, runs and survivors of the first race

de = result.algorithm(max_nfe=20_000)   # the tuned algorithm, ready to use
```

`budget` counts runs, not evaluations, and each run uses at most `max_nfe_per_run` evaluations. With `output`, every run is saved, and the same call resumes an interrupted tuning. The result depends only on `seed`, not on `n_jobs`.

### Choosing what to tune

`ypea.tuning.space(ypea.DE)` shows the built-in space: the type, typical range and valid range of each setting, and in `.fixed` the settings left out and why. Fix settings with `fixed`, or pass your own space:

```python
from ypea.tuning import Space, categorical, integer, real

space = Space({
    "crossover_prob": real(0.5, 1.0),
    "pop_size": integer(20, 200, log=True),
    "base_vector": categorical("rand", "best"),
})
result = tune(ypea.DE, train, budget=1000, space=space, fixed={"beta_min": 0.3, "beta_max": 0.7})
```

Fewer tuned settings need a smaller budget. When the budget is too small, tuning stops early with a warning, and `result.runs` shows how many runs it used.

## Sweeps

A sweep runs every setting on every problem `runs` times and returns an experiment `Report`:

```python
from ypea.tuning import sweep

report = sweep(ypea.DE, {"crossover_prob": [0.1, 0.5, 0.9], "pop_size": [20, 50]}, train,
               runs=10, max_nfe=20_000, n_jobs=4)
report.table().to_markdown("sweep.md")

# 20 random settings from the built-in space
report = sweep(ypea.DE, None, train, n=20, runs=5, max_nfe=20_000)
```

A sweep is easier to explain than a race and shows how each setting behaves, but it needs many more runs for the same coverage.

## Reporting tuned settings fairly

1. Tune and test on different instances: other shift and rotation seeds (for example `seed=1` to tune and `seed=2` to test), other dimensions or other functions. With CEC suites, tune on one suite and test on another.

2. Give every algorithm in a comparison the same tuning budget and `max_nfe_per_run`, and tune them all or none.

3. Report the setup: the space, the budget, `max_nfe_per_run`, the tuning instances, the seed and the ypea version. The `output` folder holds `tune.json` with the result and the history of every iteration.

4. Report the tuned values next to the defaults, with test results for both.

## References

M. Lopez-Ibanez, J. Dubois-Lacoste, L. Perez Caceres, M. Birattari and T. Stutzle (2016). The irace package: Iterated racing for automatic algorithm configuration. Operations Research Perspectives 3, 43 to 58.

M. Birattari, T. Stutzle, L. Paquete and K. Varrentrapp (2002). A racing algorithm for configuring metaheuristics. Proceedings of GECCO 2002, 11 to 18.
