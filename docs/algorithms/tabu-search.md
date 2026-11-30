# Tabu Search (TS)

A local search for combinatorial problems such as tours and assignments. It also accepts worse moves and forbids undoing recent ones, so it can leave local optima.

::: ypea.algorithms.tabu.TabuSearch

`ypea.TS` is the same class.

The moves of each variable type are listed in [Neighborhoods](../api/neighborhoods.md).

## Example

```python
import ypea

problem = ypea.problems.random_tsp(50, seed=2)

alg = ypea.TabuSearch(max_nfe=50_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
TS on random_tsp50
  best objective value: 575.233
  feasible: True (violation 0)
  evaluations: 50000, iterations: 57, time: 0.309 s, stopped by: max_nfe
```
