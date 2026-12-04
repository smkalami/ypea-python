# CMA-ES with Restarts and Increasing Population Size (IPOP-CMA-ES)

CMA-ES that restarts with a larger population whenever it stalls. Use it for continuous problems with many local optima and a large budget.

::: ypea.algorithms.ipop_cmaes.IPOPCMAES

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.IPOPCMAES(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
IPOP-CMA-ES on sphere
  best objective value: 3.48847e-15
  feasible: True (violation 0)
  evaluations: 20000, iterations: 868, time: 0.174 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![IPOP-CMA-ES solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-ipop-cmaes.png)
  <figcaption>IPOP-CMA-ES with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the points sampled in that iteration. In this run they settle near a neighboring minimum, and no restart happens within the 50 iterations, as the note on the curve says. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
