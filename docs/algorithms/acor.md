# Ant Colony Optimization for Continuous Domains (ACOR)

Ant colony optimization for continuous problems. For discrete problems use the classic [ant colony algorithms](ant-colony.md).

::: ypea.algorithms.acor.ACOR

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.ACOR(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
ACOR on sphere
  best objective value: 3.4107
  feasible: True (violation 0)
  evaluations: 20000, iterations: 398, time: 0.308 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![ACOR solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-acor.png)
  <figcaption>ACOR with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the solutions in its archive. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
