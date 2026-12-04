# Simulated Annealing (SA)

A method that sometimes accepts worse solutions, less often as the temperature falls, so it can leave local optima. It works on continuous problems and, with `space="native"`, directly on permutations, selections and binary variables (see [Native operators](../guide/operators.md)).

::: ypea.algorithms.sa.SA

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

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
  <figcaption>SA with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the current solutions after each temperature stage. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
