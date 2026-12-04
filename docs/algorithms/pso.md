# Particle Swarm Optimization (PSO)

A swarm method for continuous problems and a simple first try.

::: ypea.algorithms.pso.PSO

`pso.use_constriction_coeffs(phi1=2.05, phi2=2.05)` sets `w`, `c1` and `c2` to the constriction coefficients of Clerc and Kennedy (2002).

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.PSO(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
PSO on sphere
  best objective value: 0.00211644
  feasible: True (violation 0)
  evaluations: 20000, iterations: 199, time: 0.0184 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![PSO solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-pso.png)
  <figcaption>PSO with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the particles. The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
