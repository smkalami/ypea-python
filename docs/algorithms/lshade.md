# Success History based Adaptive Differential Evolution with Linear Population Size Reduction (L-SHADE)

SHADE with a population that shrinks over the run. One of the strongest methods here for continuous problems with a large budget (10 000 evaluations per dimension or more).

::: ypea.algorithms.adaptive_de.LSHADE

The rules it shares with JADE and SHADE are on the [JADE](jade.md#rules-shared-with-shade-and-l-shade) page.

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.LSHADE(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
L-SHADE on sphere
  best objective value: 4.58976e-08
  feasible: True (violation 0)
  evaluations: 20000, iterations: 250, time: 0.072 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![L-SHADE solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-lshade.png)
  <figcaption>L-SHADE with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the current population, which shrinks as the run goes on. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
