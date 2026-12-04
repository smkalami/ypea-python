# Nelder-Mead Simplex (NM)

::: ypea.algorithms.nelder_mead.NelderMead

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.NelderMead(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
NM on sphere
  best objective value: 1.92627e-17
  feasible: True (violation 0)
  evaluations: 20000, iterations: 15821, time: 5.96 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![Nelder-Mead solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-nelder-mead.png)
  <figcaption>Nelder-Mead with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the three vertices of the simplex, joined by its outline. It contracts near a neighboring minimum, so the last two maps are close-ups around the best vertex. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
