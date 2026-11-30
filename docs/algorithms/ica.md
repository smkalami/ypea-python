# Imperialist Competitive Algorithm (ICA)

A population method for continuous problems.

::: ypea.algorithms.ica.ICA

## Example

```python
import ypea

problem = ypea.Problem(ypea.Real("x", shape=20, lb=-10, ub=10),
                       lambda sol: ypea.benchmarks.sphere(sol.x), vectorized=True, name="sphere")

alg = ypea.ICA(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
ICA on sphere
  best objective value: 4.39167e-08
  feasible: True (violation 0)
  evaluations: 20000, iterations: 199, time: 0.0376 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![ICA solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-ica.png)
  <figcaption>ICA with default settings on Rastrigin in two dimensions.</figcaption>
</figure>
