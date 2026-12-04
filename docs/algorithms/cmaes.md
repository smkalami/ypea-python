# Covariance Matrix Adaptation Evolution Strategy (CMA-ES)

::: ypea.algorithms.cmaes.CMAES

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.CMAES(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
CMA-ES on sphere
  best objective value: 0
  feasible: True (violation 0)
  evaluations: 20000, iterations: 1667, time: 0.224 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![CMA-ES solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-cmaes.png)
  <figcaption>CMA-ES with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the points sampled in that iteration. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
