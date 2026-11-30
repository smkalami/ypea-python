# Variable Neighborhood Search (VNS)

A local search for combinatorial problems such as tours and assignments. It leaves a local optimum by jumping to farther and farther neighbors.

::: ypea.algorithms.vns.VNS

The moves of each variable type are listed in [Neighborhoods](../api/neighborhoods.md).

## Example

```python
import ypea

problem = ypea.problems.random_tsp(50, seed=2)

alg = ypea.VNS(max_nfe=50_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
VNS on random_tsp50
  best objective value: 594.037
  feasible: True (violation 0)
  evaluations: 50000, iterations: 9, time: 2.52 s, stopped by: max_nfe
```
