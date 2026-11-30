# YPEA for Python

Yarpiz Evolutionary Algorithms (YPEA) lets you define an optimization problem once and solve it with any of 26 metaheuristics. YPEA started some years ago as a [MATLAB toolbox](https://github.com/smkalami/ypea). This Python version replaces it, redesigned, with known defects fixed.

**Status:** early development (0.10.0).

## Install

```
pip install ypea              # core, needs only NumPy
pip install "ypea[plot]"      # with matplotlib for plots
pip install "ypea[stats]"     # with SciPy for the statistical tests of experiments
pip install "ypea[all]"       # with both
```

Python 3.12 or newer. To work on YPEA itself, clone the repository and run `pip install -e ".[dev]"`.

## Example

Find 20 real numbers in [-10, 10] that minimize the sphere function:

```python
import ypea

problem = ypea.Problem(
    vars=ypea.Real("x", shape=20, lb=-10, ub=10),
    objective=lambda sol: ypea.benchmarks.sphere(sol.x),
)

result = ypea.GA(max_nfe=20_000).solve(problem, seed=1)

print(result.best.obj_value)
```

```
8.495166950680593e-12
```

Any other algorithm solves the same problem, for example `ypea.LSHADE(max_nfe=20_000).solve(problem, seed=1)`.

## Features

- **26 algorithms:** ABC, ACOR, BA, BBO, CA, CMA-ES, DE, FA, GA, HS, ICA, IWO, PSO, SA and TLBO, the modern baselines JADE, SHADE, L-SHADE and IPOP-CMA-ES, the multi-objective algorithms NSGA-II, NSGA-III, MOEA/D, MOPSO and SPEA2, and the reference methods Random Search and Nelder-Mead.
- **Every variable type for every algorithm:** real, integer, binary, permutation, selection, partition and fixed sum variables, all encoded in [0, 1]. GA, SA, NSGA-II, NSGA-III, SPEA2 and MOEA/D can also work on the variables directly with native operators (`space="native"`).
- **Built-in constraints:** the objective may return `(f, g)` with `g <= 0`. Deb's feasibility rules by default, or a penalty.
- **Reproducible and exact:** the same seed gives the same result, the evaluation budget is never exceeded, and every improvement is recorded. `seed=ypea.StudioRng(n)` draws the same numbers as YPEA Studio.
- **Fast:** vectorized objectives and parallel evaluation.
- **Multiple objectives:** Pareto fronts, ZDT, DTLZ and WFG problems, and the GD, IGD and hypervolume indicators.
- **Benchmarks:** 26 classic functions with optional shift and rotation, and CEC 2017 and CEC 2022, checked against the official C code.
- **Test problems:** engineering design, TSP, knapsack, QAP, n-Queens, vehicle routing, generalized assignment, hub location and transportation, with readers for the standard instance libraries.
- **Experiments:** many algorithms on many problems, in parallel and resumable, with Wilcoxon, Friedman and Holm tests, CSV, LaTeX, Markdown and HTML tables, figures and a one-page HTML report.

## Documentation

The [documentation](https://smkalami.github.io/ypea-python/) has a user guide, one page per algorithm and the API reference. The [`examples`](https://github.com/smkalami/ypea-python/tree/main/examples) folder has complete scripts. If you used the original toolbox, read the [changes from the original toolbox](https://smkalami.github.io/ypea-python/changes/) first.

## Citing

For this Python version (see `CITATION.cff`):

Mostapha Kalami Heris, YPEA: Yarpiz Evolutionary Algorithms for Python, version 0.10.0, 2026. https://github.com/smkalami/ypea-python

To cite the original toolbox, see [Citing](https://smkalami.github.io/ypea-python/citing/).

## License

MIT

MATLAB is a registered trademark of The MathWorks, Inc.
