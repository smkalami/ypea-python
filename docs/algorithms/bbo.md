# Biogeography-based Optimization (BBO)

An evolutionary method for continuous problems, close in spirit to a genetic algorithm.

::: ypea.algorithms.bbo.BBO

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.BBO(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
BBO on sphere
  best objective value: 0.00193436
  feasible: True (violation 0)
  evaluations: 20000, iterations: 199, time: 0.0856 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![BBO solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-bbo.png)
  <figcaption>BBO with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the habitats. Many of them sit on the same spot once the population converges, so the last two maps are close-ups around the best solution, and a number gives how many habitats share a spot. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
