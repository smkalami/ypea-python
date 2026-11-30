# Artificial Bee Colony (ABC)

A swarm method for continuous problems, with few settings to tune.

::: ypea.algorithms.bee_colony.ABC

## Example

```python
import ypea

problem = ypea.Problem(ypea.Real("x", shape=20, lb=-10, ub=10),
                       lambda sol: ypea.benchmarks.sphere(sol.x), vectorized=True, name="sphere")

alg = ypea.ABC(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
ABC on sphere
  best objective value: 0.00190007
  feasible: True (violation 0)
  evaluations: 20000, iterations: 100, time: 0.0246 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![ABC solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-abc.png)
  <figcaption>ABC with default settings on Rastrigin in two dimensions.</figcaption>
</figure>
