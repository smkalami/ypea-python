# Firefly Algorithm (FA)

A swarm method for continuous problems, designed for functions with many local optima.

::: ypea.algorithms.fa.FA

## Example

```python
import ypea

problem = ypea.Problem(ypea.Real("x", shape=20, lb=-10, ub=10),
                       lambda sol: ypea.benchmarks.sphere(sol.x), vectorized=True, name="sphere")

alg = ypea.FA(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
FA on sphere
  best objective value: 0.00716182
  feasible: True (violation 0)
  evaluations: 20000, iterations: 199, time: 0.688 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![FA solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-fa.png)
  <figcaption>FA with default settings on Rastrigin in two dimensions.</figcaption>
</figure>
