# Biogeography-based Optimization (BBO)

An evolutionary method for continuous problems, close in spirit to a genetic algorithm.

::: ypea.algorithms.bbo.BBO

## Example

```python
import ypea

problem = ypea.Problem(ypea.Real("x", shape=20, lb=-10, ub=10),
                       lambda sol: ypea.benchmarks.sphere(sol.x), vectorized=True, name="sphere")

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
  <figcaption>BBO with default settings on Rastrigin in two dimensions.</figcaption>
</figure>
