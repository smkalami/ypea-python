# NSGA-III

For problems with three or more objectives. Reference points keep the front well spread.

::: ypea.algorithms.nsga.NSGAIII

## Reference points and population size

| Objectives | `divisions` | Reference points | Population | Source |
|---|---|---|---|---|
| 2 | 99 | 100 | 100 | ypea |
| 3 | 12 | 91 | 92 | Table I of the paper |
| 4 | 8 | 165 | 168 | ypea |
| 5 | 6 | 210 | 212 | Table I |
| 6, 7, 9 | (3, 2) | 77, 112, 210 | 80, 112, 212 | ypea |
| 8 | (3, 2) | 156 | 156 | Table I |
| 10 | (3, 2) | 275 | 276 | Table I |
| 15 | (2, 1) | 135 | 136 | Table I |
| 11 to 14, 16 or more | (2, 1) | 77 for 11 | 80 for 11 | ypea |

`ypea.algorithms.nsga.reference_points(m, divisions)` gives the points, and `alg.ref_points` holds those of the last run.

## Example

Solve DTLZ2 with three objectives and measure the distance of the front to the true front:

```python
import ypea
from ypea.benchmarks import dtlz2, pareto_front
from ypea.indicators import igd

problem = ypea.Problem(
    ypea.Real("x", shape=12),
    lambda sol: dtlz2(sol.x, m=3),
    n_obj=3,
    vectorized=True,
    name="dtlz2",
)

alg = ypea.NSGAIII(max_nfe=5_000)
result = alg.solve(problem, seed=1)

true_front = pareto_front("dtlz2", 1000, m=3)
score = igd(result.front.obj_values, true_front)
print(len(result.front), score)
```

```text
865 0.03329507374582301
```

## Front on ZDT1

<figure markdown="span">
  ![Front found by NSGA-III on ZDT1](../assets/figures/algorithm-nsga3.png)
  <figcaption>NSGA-III with default settings on ZDT1 with 10 variables, 10 000 evaluations (seed 1), a separate run from the example above. Each dot is one solution of <code>result.front</code>, and the dashed line is the true front.</figcaption>
</figure>
