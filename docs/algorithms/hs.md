# Harmony Search (HS)

A simple method for continuous problems that keeps a small memory of good solutions.

::: ypea.algorithms.hs.HS

## Example

```python
import ypea

problem = ypea.Problem(ypea.Real("x", shape=20, lb=-10, ub=10),
                       lambda sol: ypea.benchmarks.sphere(sol.x), vectorized=True, name="sphere")

alg = ypea.HS(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
HS on sphere
  best objective value: 9.91824e-10
  feasible: True (violation 0)
  evaluations: 20000, iterations: 1000, time: 0.0867 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![HS solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-hs.png)
  <figcaption>HS with default settings on Rastrigin in two dimensions.</figcaption>
</figure>
