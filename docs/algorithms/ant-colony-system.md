# Ant Colony System (ACS)

An ant colony algorithm for discrete problems such as tours. Ants often take the best choice, and only the best solution adds pheromone, so it converges quickly.

::: ypea.algorithms.aco.AntColonySystem

`ypea.ACS` is the same class. The settings shared by the three ant colony classes, and how each variable type is built, are on [Ant colony optimization](ant-colony.md).

## Example

The heuristic makes a large difference on tours: without it the ants learn from the pheromone alone.

```python
import numpy as np
import ypea

problem = ypea.problems.random_tsp(50, seed=2)
distances = problem.objective.distances
n = len(distances)
heuristic = {"tour": 1 / (distances + np.eye(n))}  # the diagonal is never used

alg = ypea.AntColonySystem(heuristic=heuristic, max_nfe=50_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
ACS on random_tsp50
  best objective value: 582.833
  feasible: True (violation 0)
  evaluations: 50000, iterations: 5000, time: 29.1 s, stopped by: max_nfe
```
