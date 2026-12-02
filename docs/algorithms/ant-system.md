# Ant System (AS)

The first ant colony algorithm, for discrete problems such as tours. It is mainly a baseline: ACS and MMAS usually do better.

::: ypea.algorithms.aco.AntSystem

`ypea.AS` is the same class. `elitist=` gives Elitist AS and `rank=` gives rank-based AS. The settings shared by the three ant colony classes, and how each variable type is built, are on [Ant colony optimization](ant-colony.md).

## Example

The heuristic makes a large difference on tours: without it the ants learn from the pheromone alone.

```python
import numpy as np
import ypea

problem = ypea.problems.random_tsp(50, seed=2)
distances = problem.objective.distances
n = len(distances)
heuristic = {"tour": 1 / (distances + np.eye(n))}  # the diagonal is never used

alg = ypea.AntSystem(heuristic=heuristic, max_nfe=50_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
AS on random_tsp50
  best objective value: 598.431
  feasible: True (violation 0)
  evaluations: 50000, iterations: 1000, time: 5.75 s, stopped by: max_nfe
```
