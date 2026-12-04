# Success History based Adaptive Differential Evolution (SHADE)

Differential evolution that adapts its scale factor F and crossover rate CR from a memory of recent successes. A strong choice for continuous problems with a large budget.

::: ypea.algorithms.adaptive_de.SHADE

The rules it shares with JADE and L-SHADE are on the [JADE](jade.md#rules-shared-with-shade-and-l-shade) page.

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.SHADE(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
SHADE on sphere
  best objective value: 1.64967e-07
  feasible: True (violation 0)
  evaluations: 20000, iterations: 199, time: 0.0545 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![SHADE solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-shade.png)
  <figcaption>SHADE with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the current population, whose size stays fixed. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
