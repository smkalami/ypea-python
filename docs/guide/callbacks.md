# Callbacks

A callback is a function that `solve` calls after every iteration, with the algorithm as its argument. Use one to record progress, show it, or stop a run on your own rule. This example minimizes the sum of squares of 10 variables with DE for 50 iterations and stores the best value after each one:

```python
import numpy as np
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=10, lb=-5, ub=5),
    lambda sol: np.sum(sol.x**2),
    name="sphere",
)

values = []


def record(alg):
    values.append(alg.best.obj_value)


result = ypea.DE(max_iter=50).solve(problem, seed=1, callbacks=[record])
print(len(values), values[-1] == result.best.obj_value)
```

```text
50 True
```

The list has one value per iteration, and the last equals the final best value.

A callback may read, but should not change, the state of the run:

| Attribute | Meaning |
|---|---|
| `alg.iter` | the current iteration |
| `alg.nfe` | evaluations so far |
| `alg.best` | the best solution so far, with `best.obj_value`, `best.violation` and its codes `best.X[0]` |
| `alg.pop` | the current population (`pop.X` codes, `pop.F` objective values, `pop.V` violations) |
| `alg.problem` | the problem, for example `alg.problem.decode_one(alg.best.X[0])` |

These attributes, together with `alg.front` in multi-objective runs, `alg.rng` and `alg.seed`, are stable. Other attributes that an algorithm keeps during a run (for example `sigma` in CMA-ES or `tau` in the ant colony methods) are internal and may change between releases.

## Stopping a run

A callback that returns True stops the run, with the stop reason `"callback"`. Here the run stops as soon as the best value drops below 0.001:

```python
import numpy as np
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=10, lb=-5, ub=5),
    lambda sol: np.sum(sol.x**2),
    name="sphere",
)


def good_enough(alg):
    return alg.best.obj_value < 1e-3


result = ypea.DE(max_iter=1000).solve(problem, seed=1, callbacks=[good_enough])
print(result.stop_reason, result.iterations)
```

```text
callback 118
```

For a fixed goal, the `target` setting does this without a callback.

## Start and end

A callable object may also have `on_start(alg)` and `on_end(alg, result)` methods, called before the first iteration and after the last. Such a class can update a plot or write a log. `ypea.callbacks.Print` is one. It prints the best value and NFE (the number of function evaluations used), here every 10 iterations:

```python
import numpy as np
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=10, lb=-5, ub=5),
    lambda sol: np.sum(sol.x**2),
    name="sphere",
)

printer = ypea.callbacks.Print(every=10)
result = ypea.DE(max_iter=30).solve(problem, seed=1, callbacks=[printer])
```

```text
Differential Evolution (DE) started on sphere
Iteration 10: Best Obj. Value = 10.9784, NFE = 1100
Iteration 20: Best Obj. Value = 5.83877, NFE = 2100
Iteration 30: Best Obj. Value = 2.09417, NFE = 3100
Finished: max_iter, best = 2.09417
```
