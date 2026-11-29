# Random Search (RS)

::: ypea.algorithms.random_search.RandomSearch

## Example

```python
import ypea

problem = ypea.Problem(ypea.Real("x", shape=20, lb=-10, ub=10),
                       lambda sol: ypea.benchmarks.sphere(sol.x), vectorized=True, name="sphere")

alg = ypea.RandomSearch(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
RS on sphere
  best objective value: 174.659
  feasible: True (violation 0)
  evaluations: 20000, iterations: 199, time: 0.0629 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![Random Search solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-random-search.png)
  <figcaption>Random Search with default settings on Rastrigin in two dimensions.</figcaption>
</figure>
