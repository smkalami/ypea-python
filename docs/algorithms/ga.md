# Genetic Algorithm (GA)

The classic evolutionary method, with crossover and mutation on a population. It works on continuous problems and, with `space="native"`, directly on permutations, selections and binary variables (see [Native operators](../guide/operators.md)).

::: ypea.algorithms.ga.GA

## Long runs and combinatorial problems

The mutation step shrinks by `mutation_step_size_damp` (0.99 by default) every iteration, so after 500 iterations it is below 1% of its start value. On continuous problems this gives the final precision. On routes, assignments and knapsacks the search stops moving, and more evaluations do not help. For those problems, and for long runs, set `mutation_step_size_damp=1`. It does worse on continuous problems, so the default stays 0.99.

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.GA(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
GA on sphere
  best objective value: 8.49517e-12
  feasible: True (violation 0)
  evaluations: 20000, iterations: 199, time: 0.043 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![GA solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-ga.png)
  <figcaption>GA with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the current population. Once they share one spot, the curve still shows how close they are. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
