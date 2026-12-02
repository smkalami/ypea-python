# Sequence

::: ypea.algorithms.sequence.Sequence

A typical use is a global method followed by a local one: a population method explores, and a
local search or CMA-ES refines what it found.

## Example

```python
import ypea

problem = ypea.benchmarks.problem("rastrigin", 10)

stages = [
    ypea.DE(),
    ypea.CMAES(),
]

alg = ypea.Sequence(stages, shares=[0.7, 0.3], max_nfe=50_000)
result = alg.solve(problem, seed=1)
print(result.summary())
for stage in result.extra["stages"]:
    print(stage["algorithm"], stage["start_nfe"], stage["end_nfe"], stage["stop_reason"])
```

```text
Sequence on rastrigin_d10
  best objective value: 4.9748
  error: 4.9748
  feasible: True (violation 0)
  evaluations: 50000, iterations: 1849, time: 0.315 s, stopped by: max_nfe
DE 0 35000 max_nfe
CMA-ES 35000 50000 max_nfe
```
