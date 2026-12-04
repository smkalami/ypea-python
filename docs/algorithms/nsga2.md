# NSGA-II

The standard method for problems with two or three objectives.

::: ypea.algorithms.nsga.NSGAII

## Example

Solve ZDT1 (30 variables, two objectives) and measure the distance of the front to the true Pareto front:

```python
import ypea
from ypea.benchmarks import pareto_front, zdt1
from ypea.indicators import igd

problem = ypea.Problem(
    ypea.Real("x", shape=30),
    lambda sol: zdt1(sol.x),
    n_obj=2,
    vectorized=True,
    name="zdt1",
)

alg = ypea.NSGAII(max_nfe=5_000)
result = alg.solve(problem, seed=1)

true_front = pareto_front("zdt1", 1000)
score = igd(result.front.obj_values, true_front)
print(len(result.front), score)
```

```text
63 0.11675501113771417
```

Other operators from `ypea.operators` replace the defaults, for example `ypea.NSGAII(crossover=ypea.operators.SBX(eta=15))`.

## Front on ZDT1

<figure markdown="span">
  ![Front found by NSGA-II on ZDT1](../assets/figures/algorithm-nsga2.png)
  <figcaption>NSGA-II with default settings on ZDT1 with 10 variables, 10 000 evaluations (seed 1), a separate run from the example above. Each dot is one solution of <code>result.front</code>, and the dashed line is the true front.</figcaption>
</figure>
