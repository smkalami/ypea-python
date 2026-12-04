# Strength Pareto Evolutionary Algorithm 2 (SPEA2)

An evolutionary method for problems with several objectives.

::: ypea.algorithms.spea2.SPEA2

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

alg = ypea.SPEA2(max_nfe=10_000)
result = alg.solve(problem, seed=1)

true_front = pareto_front("zdt1", 500)
score = igd(result.front.obj_values, true_front)
print(len(result.front), score)
```

```text
163 0.017031707379413015
```

## Front on ZDT1

<figure markdown="span">
  ![Front found by SPEA2 on ZDT1](../assets/figures/algorithm-spea2.png)
  <figcaption>SPEA2 with default settings on ZDT1 with 10 variables, 10 000 evaluations (seed 1), a separate run from the example above. Each dot is one solution of <code>result.front</code>, and the dashed line is the true front.</figcaption>
</figure>
