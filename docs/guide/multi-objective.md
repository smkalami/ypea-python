# Multiple objectives

Many problems have several goals that pull against each other, such as cost and quality. One solution *dominates* another (Pareto dominance) when it is at least as good in every objective and better in at least one. The solutions that no other solution dominates form the *Pareto front*: the best trade-offs, where improving one objective makes another worse. A multi-objective run returns an approximation of that front instead of a single best solution.

## Defining the problem

Give the number of objectives with `n_obj`, or one sense per objective with `sense=["min", "max"]` (`n_obj` then follows from the list). With `n_obj=m` and a single `sense`, that sense applies to all objectives.

The objective returns a list or array with one value per objective. Do not return a tuple, because a tuple means `(f, g)` or `(f, g, h)` with constraints. The example below minimizes two objectives of five real variables in [0, 1] and uses Random Search as a quick baseline:

```python
import numpy as np
import ypea


def zdt1_like(sol):
    x = sol.x
    g = 1 + 9 * np.mean(x[1:])
    return [x[0], g * (1 - np.sqrt(x[0] / g))]


problem = ypea.Problem(
    ypea.Real("x", shape=5, lb=0, ub=1),
    zdt1_like,
    n_obj=2,
    name="zdt1_like",
)
result = ypea.RandomSearch(max_nfe=5_000).solve(problem, seed=1)
print(result.summary())
```

```text
RS on zdt1_like
  front: 19 solutions, 19 feasible
  objective ranges: [1.13392e-05, 0.910699], [0.428198, 6.46732]
  evaluations: 5000, iterations: 49, time: 0.0389 s, stopped by: max_nfe
```

The summary shows the size of the front and the range of each objective over it. An evaluation is one call of the objective function, and `max_nfe` is the budget of evaluations.

Constraints work as with one objective: return `(f, g)` or `(f, g, h)`, where `f` is the list of objective values (see [Objectives and constraints](objectives.md)). A vectorized objective returns `f` with shape (n, m).

## Algorithms

`NSGAII`, `NSGAIII`, `MOEAD`, `MOPSO` and `SPEA2` solve only problems with several objectives. `RandomSearch` solves both kinds, which makes it a baseline. The other algorithms raise an error on a problem with several objectives.

To use a single-objective algorithm anyway, turn the problem into one objective with `ypea.scalarize`. The weighted sum minimizes `sum(w_i * f_i)` and reaches only the convex parts of a front. Tchebycheff minimizes `max(w_i * |f_i - z_i|)`, where `z` is an ideal point at least as good as the best value of each objective, and it can reach every point. Each weight vector gives one point of the front:

```python
import numpy as np
import ypea


def zdt1_like(sol):
    x = sol.x
    g = 1 + 9 * np.mean(x[1:])
    return [x[0], g * (1 - np.sqrt(x[0] / g))]


problem = ypea.Problem(ypea.Real("x", shape=5, lb=0, ub=1), zdt1_like, n_obj=2)
single = ypea.scalarize(problem, weights=[0.5, 0.5])                      # weighted sum
tcheb = ypea.scalarize(problem, [0.5, 0.5], "tchebycheff", ideal=[0, 0])  # Tchebycheff
result = ypea.LSHADE(max_nfe=5_000).solve(tcheb, seed=1)

best = result.best.solution
values = zdt1_like(best)  # both objectives of the best solution
print(best.x.round(3), np.round(values, 3))
```

```text
[0.382 0.    0.    0.    0.   ] [0.382 0.382]
```

With equal weights and the ideal point (0, 0), Tchebycheff finds the point of the front where both objectives are equal.

## The front

The run keeps every non-dominated solution it finds, updated after every evaluation. `result.front` holds them, sorted by the first objective. This example prints the size of the front and the objective values of its first three members, then the first member itself:

```python
import numpy as np
import ypea


def zdt1_like(sol):
    x = sol.x
    g = 1 + 9 * np.mean(x[1:])
    return [x[0], g * (1 - np.sqrt(x[0] / g))]


problem = ypea.Problem(ypea.Real("x", shape=5, lb=0, ub=1), zdt1_like, n_obj=2)
result = ypea.RandomSearch(max_nfe=5_000).solve(problem, seed=1)
front = result.front
print(len(front), front.obj_values[:3].round(3))
print(front[0].solution.x.round(3), front[0].obj_value.round(3), front[0].feasible)
```

```text
19 [[0.    6.467]
 [0.    5.841]
 [0.    5.603]]
[0.    0.697 0.19  0.804 0.742] [0.    6.467] True
```

| Field | Shape | Meaning |
|---|---|---|
| `positions` | (k, code_size) | the codes, the internal form of each solution with every entry in [0, 1] |
| `obj_values` | (k, m) | the objective values |
| `violations` | (k,) | the total constraint violations |
| `solutions` | k | the decoded solutions |
| `feasible` | (k,) | True for each feasible solution |

`front[i]` is an `Individual` whose `obj_value` is an array. `result.best`, `result.best_feasible` and `result.error` are None, because no single solution is best.

### Choosing one solution

In the end, one solution has to be chosen from the front. Three methods each return the index of a solution. They work on normalized objectives, where 0 is the best value of an objective on the front and 1 its worst:

```python
import numpy as np
import ypea


def zdt1_like(sol):
    x = sol.x
    g = 1 + 9 * np.mean(x[1:])
    return [x[0], g * (1 - np.sqrt(x[0] / g))]


problem = ypea.Problem(ypea.Real("x", shape=5, lb=0, ub=1), zdt1_like, n_obj=2)
result = ypea.NSGAII(max_nfe=5_000).solve(problem, seed=1)
front = result.front

knee = front[front.knee()]
compromise = front[front.compromise()]
favor_first = front[front.by_weights([3, 1])]

print(len(front))
print("knee        ", knee.obj_value.round(3))
print("compromise  ", compromise.obj_value.round(3))
print("weights 3, 1", favor_first.obj_value.round(3))
```

```text
627
knee         [0.202 0.551]
compromise   [0.313 0.441]
weights 3, 1 [0.053 0.77 ]
```

| Method | The solution it returns |
|---|---|
| `knee()` | The one with the smallest sum of normalized objectives. For two objectives it is the point farthest from the line through the two ends of the front (Das 1999). Near it, a small gain in one objective costs a large loss in the other. |
| `compromise()` | The one closest to the ideal point, which has the best value of every objective (Zeleny 1973). |
| `by_weights(weights)` | The one whose pseudo weights (Deb 2001) are closest to your weights, one importance per objective. `[3, 1]` asks for a solution that favors the first objective three to one. |

`front.pseudo_weights()` gives the pseudo weights of every solution, and `front.normalized()` the normalized objectives. Maximized objectives are handled by their sense.

The front uses constrained domination (Deb et al. 2002), whatever the problem's `constraints` setting. Once a feasible solution exists, the front holds only feasible solutions that no other member dominates. Before that, it holds the least violating solutions, and among equal violations the non-dominated ones. Duplicates do not enter. With `constraints="penalty"`, the algorithms themselves compare solutions by Pareto dominance of the penalized objective values.

The front grows without limit by default. Multi-objective algorithms take `max_archive`, for example `ypea.NSGAII(max_archive=100)`. After each batch of evaluations, the most crowded members (smallest crowding distance) are removed one at a time until the front fits. The extreme solutions of each objective always stay.

<figure markdown="span">
  ![Front found by NSGA-II on ZDT1](../assets/figures/front.svg)
  <figcaption>The front of NSGA-II with default settings on ZDT1 (30 variables) after 20 000 evaluations, with the true front as a dashed line.</figcaption>
</figure>

## History and trace

`result.history` has one entry per iteration with `archive_size` (the size of the front) and `best_violation` (the smallest violation in it). `best_obj_value` is NaN.

The trace has one entry per solution that entered the front: `trace_nfe` (the evaluation that found it), `trace_obj_value` (shape (entries, m)), `trace_violation`, and `trace_removed_nfe` (the evaluation that pushed it out, or -1 if it is still in). `history.front_at(nfe)` returns the objective values of the front after `nfe` evaluations, so you can rebuild the front at any budget, for example to compute an indicator over the run. `history.front_mask(nfe)` gives the matching trace entries as a boolean mask, for example for `trace_violation`.

```python
import numpy as np
import ypea


def zdt1_like(sol):
    x = sol.x
    g = 1 + 9 * np.mean(x[1:])
    return [x[0], g * (1 - np.sqrt(x[0] / g))]


problem = ypea.Problem(ypea.Real("x", shape=5, lb=0, ub=1), zdt1_like, n_obj=2)
result = ypea.RandomSearch(max_nfe=5_000).solve(problem, seed=1)
for nfe in (100, 1_000, 5_000):
    front = result.history.front_at(nfe)
    print(nfe, len(front), front.min(axis=0).round(3))
```

```text
100 6 [0.024 1.103]
1000 8 [0.    0.727]
5000 19 [0.    0.428]
```

Each line shows the budget, the size of the front at that point, and the best value of each objective in it.

[Ask and tell](ask-tell.md) and [experiments](experiments.md#several-objectives) work with several objectives too: `tell` takes one list or array of objective values per solution, and experiments report IGD and hypervolume with the same statistical tests. The ZDT, DTLZ and WFG test problems, their true fronts, quality indicators and front plots are on [Multi-objective benchmarks](multi-objective-problems.md).

## Operators for multi-objective algorithms

An operator creates new solutions from existing ones: crossover mixes two parents, and mutation changes one. The multi-objective genetic algorithms use simulated binary crossover (SBX) and polynomial mutation (Deb et al. 2002) by default, `SBX` and `PolynomialMutation` in `ypea.operators`. They work on the [0, 1] codes, so they apply to every variable type. `crossover=` and `mutation=` take other operators (see [Operators as settings](operators.md#operators-as-settings)), and with `space="native"` non-real variables get operators made for their type (see [Several objectives](operators.md#several-objectives)).

<figure markdown="span">
  ![Distributions of SBX children and mutants](../assets/figures/operators.svg)
  <figcaption>Where the children of SBX (left) and the mutants of polynomial mutation (right) land, with the operator applied on every draw: 20 000 parent pairs give 40 000 SBX children, and 20 000 mutations of 0.3. A larger eta (solid) keeps them closer to the parents.</figcaption>
</figure>
