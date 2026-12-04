# Multi-Objective Particle Swarm Optimization (MOPSO)

Particle swarm optimization for problems with several objectives.

::: ypea.algorithms.mopso.MOPSO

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

alg = ypea.MOPSO(max_nfe=10_000)
result = alg.solve(problem, seed=1)

true_front = pareto_front("zdt1", 500)
score = igd(result.front.obj_values, true_front)
print(len(result.front), score)
```

```text
64 0.19732802865684645
```

## Front on ZDT1

<figure markdown="span">
  ![Front found by MOPSO on ZDT1](../assets/figures/algorithm-mopso.png)
  <figcaption>MOPSO with default settings on ZDT1 with 10 variables, 10 000 evaluations (seed 1), a separate run from the example above. Each dot is one solution of <code>result.front</code>, and the dashed line is the true front.</figcaption>
</figure>
