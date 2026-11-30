# Variable Neighborhood Search (VNS)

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
  best objective value: 616.34
  feasible: True (violation 0)
  evaluations: 50000, iterations: 8, time: 2.16 s, stopped by: max_nfe
```
