# Hill Climbing (HC)

The simplest local search: move to a better neighbor until there is none, then restart. Use it for a quick local search, alone, inside a [memetic run](memetic.md) or as the last stage of a [Sequence](sequence.md).

::: ypea.algorithms.local_search.HillClimbing

`ypea.HC` is the same class.

The moves of each variable type are listed in [Neighborhoods](../api/neighborhoods.md).

## Example

```python
import ypea

problem = ypea.problems.random_tsp(50, seed=2)

alg = ypea.HillClimbing(max_nfe=50_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
HC on random_tsp50
  best objective value: 607.033
  feasible: True (violation 0)
  evaluations: 50000, iterations: 5011, time: 2.1 s, stopped by: max_nfe
```
