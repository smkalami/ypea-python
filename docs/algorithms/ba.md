# Bees Algorithm (BA)

A population method for continuous problems that balances local search near the best solutions with global random search.

::: ypea.algorithms.ba.BA

[Differences](../changes.md#ba) explains the origin of the probabilistic mode.

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.BA(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
BA on sphere
  best objective value: 11.2863
  feasible: True (violation 0)
  evaluations: 20000, iterations: 27, time: 0.00873 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![BA solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-ba.png)
  <figcaption>BA with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the current sites, including the random scouts that keep the search broad. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
