# MAX-MIN Ant System (MMAS)

An ant colony algorithm for discrete problems such as tours, and a strong choice among them when you have a heuristic. Pheromone stays between bounds and is reset when the search stalls, which keeps the ants exploring.

::: ypea.algorithms.aco.MaxMinAntSystem

`ypea.MMAS` is the same class. The settings shared by the three ant colony classes, and how each variable type is built, are on [Ant colony optimization](ant-colony.md).

## Example

The heuristic makes a large difference on tours: without it the ants learn from the pheromone alone.

```python
import numpy as np
import ypea

problem = ypea.problems.random_tsp(50, seed=2)
distances = problem.objective.distances
n = len(distances)
heuristic = {"tour": 1 / (distances + np.eye(n))}  # the diagonal is never used

alg = ypea.MaxMinAntSystem(heuristic=heuristic, max_nfe=50_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
MMAS on random_tsp50
  best objective value: 578.951
  feasible: True (violation 0)
  evaluations: 50000, iterations: 1000, time: 5.65 s, stopped by: max_nfe
```
