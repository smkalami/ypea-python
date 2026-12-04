# Differential Evolution (DE)

A simple and reliable method for continuous problems, and a good first try.

::: ypea.algorithms.de.DE

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.DE(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
DE on sphere
  best objective value: 0.130197
  feasible: True (violation 0)
  evaluations: 20000, iterations: 199, time: 0.0429 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![DE solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-de.png)
  <figcaption>DE with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the current population. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
