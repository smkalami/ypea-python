# Simulated Annealing (SA)

::: ypea.algorithms.sa.SA

With `space="native"` the algorithm uses operators made for each variable type. See [Native operators](../guide/operators.md).

## Example

```python
import ypea

problem = ypea.Problem(ypea.Real("x", shape=20, lb=-10, ub=10),
                       lambda sol: ypea.benchmarks.sphere(sol.x), vectorized=True, name="sphere")

alg = ypea.SA(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
SA on sphere
  best objective value: 1.60572
  feasible: True (violation 0)
  evaluations: 20000, iterations: 40, time: 0.0464 s, stopped by: max_nfe
```

`examples/tsp_sa.py` solves a traveling salesman problem with SA.

## Search on Rastrigin

<figure markdown="span">
  ![SA solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-sa.png)
  <figcaption>SA with default settings on Rastrigin in two dimensions.</figcaption>
</figure>
