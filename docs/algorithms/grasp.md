# GRASP

For discrete problems with a good greedy rule (a heuristic). It builds many greedy solutions with some randomness and improves each one with a local search.

::: ypea.algorithms.grasp.GRASP

The heuristic and the construction tables are described in
[Ant colony optimization](ant-colony.md), and the local search moves in
[Neighborhoods](../api/neighborhoods.md).

## Example

```python
import numpy as np
import ypea

problem = ypea.problems.random_tsp(50, seed=2)


def inverse_distance(problem):
    distances = problem.objective.distances
    n = len(distances)
    return {"tour": 1 / (distances + np.eye(n))}  # the diagonal is never used


alg = ypea.GRASP(heuristic=inverse_distance, max_nfe=50_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
GRASP on random_tsp50
  best objective value: 588.575
  feasible: True (violation 0)
  evaluations: 50000, iterations: 8, time: 5.29 s, stopped by: max_nfe
```
