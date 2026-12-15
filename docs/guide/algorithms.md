# Algorithms

Every algorithm is a class with the same interface: you set it up once with its settings, then call `solve(problem, seed)` to get a [`Result`](results.md).

## Choosing an algorithm

The metaheuristics and the three reference methods (Hill Climbing, Nelder-Mead and Random Search), with their settings, defaults and papers, are listed in [Algorithms](../algorithms/index.md). No algorithm wins everywhere, so compare a few on your problem with an [experiment](experiments.md). Good starting points:

- **Continuous, 10 000 evaluations per dimension or more:** L-SHADE and IPOP-CMA-ES, with JADE and SHADE close behind.
- **Smooth or badly scaled, or a small budget:** CMA-ES. Nelder-Mead for a fast local search on a few variables.
- **A simple first try:** DE or PSO.
- **Tours, assignments and other combinatorial problems:** a local search such as [Tabu Search](../algorithms/tabu-search.md), [ILS](../algorithms/ils.md) or [VNS](../algorithms/vns.md), or [MAX-MIN Ant System](../algorithms/max-min-ant-system.md) with a heuristic. They move through the problem's own moves (swaps, insertions, inversions), and on tours they do far better than population methods on codes.
- **Permutations, selections and binary problems with a population method:** GA or SA with `space="native"` (see [Native operators](operators.md)). Every other algorithm also works through the [0, 1] codes.
- **Global search, then refinement:** combine methods with [Sequence](../algorithms/sequence.md), or give a population method a local search with [`local_search=`](../algorithms/memetic.md).
- **Several objectives:** NSGA-II for two or three, NSGA-III for three or more (see [Multiple objectives](multi-objective.md)).
- **A baseline:** every method should beat Random Search on the same budget.

## How a run works

A run creates a first set of solutions, then repeats one iteration (a step that creates and evaluates new solutions) until a stopping rule is met. [Callbacks](callbacks.md) run after every iteration.

```mermaid
%%{init: {"flowchart": {"curve": "monotoneY"}}}%%
flowchart TB
    S("solve(problem, seed)") --> I("initialize: create and evaluate<br>the first solutions")
    I --> T{"stopping rule met?<br>max_iter, max_nfe, target,<br>max_time, callback"}
    T -- no --> IT("iterate: create new solutions,<br>evaluate them, select")
    IT --> CB("callbacks")
    CB --> T
    T -- yes --> R("Result")
```

## Common settings

Every algorithm accepts these, next to its own settings:

| Setting | Default | Meaning |
|---|---|---|
| `max_iter` | None | maximum number of iterations |
| `pop_size` | 100 | population size (some algorithms use another default, see their pages) |
| `max_nfe` | None | maximum number of objective function evaluations |
| `target` | None | stop when a feasible solution at least this good is found |
| `max_time` | None | stop after this many seconds |
| `display` | False | print the best value after every iteration |
| `x0` | None | starting solutions: codes, decoded solutions, `Individual` objects or a `Result`. They become the first members of the initial population (the starting point of a single-solution method, the initial mean of CMA-ES), and the rest is random. Restarts stay random |
| `local_search` | None | an algorithm, for example `HillClimbing()`, that improves some new solutions ([memetic runs](../algorithms/memetic.md)). Population methods only |
| `local_search_prob` | 0.1 | the share of new solutions improved by `local_search` |
| `local_search_nfe` | 100 | the most evaluations of one local search run |

Settings are plain attributes that you can read and change. They are checked when the algorithm is made and again when `solve` starts. Printing an algorithm shows all its settings, its own first and then the common ones:

```python
import ypea

de = ypea.DE(max_nfe=20_000, pop_size=50, crossover_prob=0.9)
de.crossover_prob = 0.5  # settings are plain attributes
print(de)
```

```text
DE(strategy='DE/rand/1/bin', base_vector='rand', diff_vectors_count=1, crossover_method='bin', crossover_prob=0.5, beta_min=0.5, beta_max=0.5, max_iter=None, pop_size=50, max_nfe=20000, target=None, max_time=None, display=False, x0=None, local_search=None, local_search_prob=0.1, local_search_nfe=100)
```

`de.params()` returns them as a dict. For more control over printing than `display`, use the `Print` [callback](callbacks.md).

## Stopping rules

A run stops at the first limit it reaches:

- `max_nfe`: never exceeded, even in the middle of an iteration.
- `max_iter`: iteration 0 is the initialization.
- `target`: a feasible solution at least as good as `target`.
- `max_time`: checked between iterations, so the run may end a little later.
- A callback that returns True (see [Callbacks](callbacks.md)).

With none of `max_iter`, `max_nfe` and `max_time` given, a run stops after 100 iterations. Otherwise only the limits you set apply. Schedules that end with the run, such as the temperature of SA, follow whichever limit binds first.

`result.stop_reason` names the rule: `"max_nfe"`, `"max_iter"`, `"target"`, `"max_time"` or `"callback"`. It can also be `"no_evaluations"` (an iteration created no new solutions, for example GA with a population of 1) or `"max_restarts"` (IPOP-CMA-ES).

This example minimizes the sum of squares of 10 variables (the sphere function, best value 0) with a budget of 50 000 evaluations and a target of 1e-6. PSO reaches the target first, so the run stops early:

```python
import numpy as np
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=10, lb=-5, ub=5),
    lambda sol: np.sum(sol.x**2),
)
result = ypea.PSO(max_nfe=50_000, target=1e-6).solve(problem, seed=1)
print(result.stop_reason, result.nfe, result.best.obj_value)
```

```text
target 32400 8.719740113894366e-07
```

The output shows the stop reason, the evaluations used and the best value found.

## Reproducibility and seeds

`solve(problem, seed=...)` takes an integer, a NumPy `Generator` or `SeedSequence`, a `ypea.StudioRng`, or None (the default) for a fresh random run. Every random number comes from the run's own generator, and each run starts from a clean state, so the same object and seed always give the same result.

Algorithms pickle with their settings only, so they are cheap to send to worker processes.

## The Studio generator

`ypea.StudioRng` is the random generator of YPEA Studio, the companion app. With it, a run in Python draws exactly the same numbers as the app with the same seed, so you can repeat a Studio run in Python and get the same result:

```python
import numpy as np
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=10, lb=-5, ub=5),
    lambda sol: np.sum(sol.x**2),
)
rng = ypea.StudioRng(123)
result = ypea.DE(max_nfe=5_000).solve(problem, seed=rng)
print(result.best.obj_value)
```

```text
0.40688034728081757
```

The seed is an integer from 0 to 4294967295. `ypea.derive_seed(base, i)` gives the seed of run `i` of a Studio experiment, and `Experiment(..., seeds="studio")` uses these seeds (see [Experiments](experiments.md)).
