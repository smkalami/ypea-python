# Cultural Algorithm (CA)

An evolutionary method for continuous problems.

::: ypea.algorithms.ca.CA

## Example

```python
import ypea

problem = ypea.Problem(ypea.Real("x", shape=20, lb=-10, ub=10),
                       lambda sol: ypea.benchmarks.sphere(sol.x), vectorized=True, name="sphere")

alg = ypea.CA(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
CA on sphere
  best objective value: 4.11972e-10
  feasible: True (violation 0)
  evaluations: 20000, iterations: 199, time: 0.134 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![CA solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-ca.png)
  <figcaption>CA with default settings on Rastrigin in two dimensions.</figcaption>
</figure>
