# Invasive Weed Optimization (IWO)

A population method for continuous problems that moves from global to local search over the run.

::: ypea.algorithms.iwo.IWO

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.IWO(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
IWO on sphere
  best objective value: 0.00466622
  feasible: True (violation 0)
  evaluations: 20000, iterations: 821, time: 0.0686 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![IWO solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-iwo.png)
  <figcaption>IWO with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the weeds that survived the competition at the end of the iteration. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
