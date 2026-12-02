# Multiobjective Evolutionary Algorithm Based on Decomposition (MOEA/D)

A decomposition method for problems with several objectives.

::: ypea.algorithms.moead.MOEAD

## Example

```python
import ypea
from ypea.benchmarks import pareto_front, zdt1
from ypea.indicators import igd

problem = ypea.Problem(
    ypea.Real("x", shape=30, lb=0, ub=1),
    lambda sol: zdt1(sol.x),
    vectorized=True,
    n_obj=2,
    name="zdt1",
)

alg = ypea.MOEAD(max_nfe=10_000)
result = alg.solve(problem, seed=1)

true_front = pareto_front("zdt1", 500)
score = igd(result.front.obj_values, true_front)
print(len(result.front), score)
```

```text
316 0.031274973995839034
```

## Front on ZDT1

<figure markdown="span">
  ![Front found by MOEA/D on ZDT1](../assets/figures/algorithm-moead.png)
  <figcaption>MOEA/D with default settings on ZDT1.</figcaption>
</figure>
