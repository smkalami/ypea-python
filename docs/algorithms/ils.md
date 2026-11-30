# Iterated Local Search (ILS)

::: ypea.algorithms.ils.ILS

The moves of each variable type are listed in [Neighborhoods](../api/neighborhoods.md).

## Example

```python
import ypea

problem = ypea.problems.random_tsp(50, seed=2)

alg = ypea.ILS(max_nfe=50_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
ILS on random_tsp50
  best objective value: 580.736
  feasible: True (violation 0)
  evaluations: 50000, iterations: 10, time: 3.64 s, stopped by: max_nfe
```
