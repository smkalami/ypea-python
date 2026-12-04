# Adaptive Differential Evolution with Optional External Archive (JADE)

Differential evolution that adapts its scale factor F and crossover rate CR during the run, so it needs little tuning. A strong choice for continuous problems.

::: ypea.algorithms.adaptive_de.JADE

## Rules shared with SHADE and L-SHADE

JADE, [SHADE](shade.md) and [L-SHADE](lshade.md) use DE/current-to-pbest/1/bin with an external archive of replaced parents, and adapt F and CR from the trial vectors that succeed.

- F is drawn from Cauchy(m_F, 0.1), again while F <= 0, and truncated to 1. CR is drawn from N(m_CR, 0.1) and clipped to [0, 1]. The means m_F and m_CR are what each algorithm adapts, and an L-SHADE slot with the terminal value gives CR = 0.
- SHADE and L-SHADE replace the parent when the trial vector is at least as good, JADE only when it is strictly better. A trial counts as a success only when it is strictly better.
- A trial component outside the bounds is set to the midpoint between the parent's value and the violated bound.

## Example

```python
import ypea

problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

alg = ypea.JADE(max_nfe=20_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
JADE on sphere
  best objective value: 1.15542e-07
  feasible: True (violation 0)
  evaluations: 20000, iterations: 199, time: 0.0549 s, stopped by: max_nfe
```

## Search on Rastrigin

<figure markdown="span">
  ![JADE solutions on Rastrigin at four iterations, and its convergence](../assets/figures/algorithm-jade.png)
  <figcaption>JADE with default settings, 50 iterations on Rastrigin in two dimensions (seed 1). The red points are the current population (its archive of replaced parents is not drawn). The open diamond is the best solution so far, and the plus sign the global minimum.</figcaption>
</figure>
