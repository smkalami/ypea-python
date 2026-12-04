# Teaching-Learning-Based Optimization (TLBO)

A population method for continuous problems that needs no tuning beyond the population size.

::: ypea.algorithms.tlbo.TLBO

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.TLBO(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
TLBO on sphere
  best objective value: 7.28338e-06
  feasible: True (violation 0)
  evaluations: 20000, iterations: 100, time: 0.0198 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![TLBO solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-tlbo.png)
  <figcaption>TLBO with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the learners. Each iteration evaluates the class twice, in the teacher and the learner phase. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
