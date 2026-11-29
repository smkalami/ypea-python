# YPEA for Python

Yarpiz Evolutionary Algorithms (YPEA) is a Python toolbox of metaheuristics. You define an optimization problem once, then solve it with any of 26 algorithms: evolutionary algorithms, swarm intelligence methods, CMA-ES, adaptive differential evolution, multi-objective algorithms, and two reference methods.

It replaces the [original YPEA toolbox](https://github.com/smkalami/ypea), redesigned, with known defects fixed and each algorithm checked against its paper.

- **One problem, every algorithm.** All variable types (real, integer, binary, permutation, selection, partition, fixed sum) are encoded in [0, 1], so every algorithm solves every problem.
- **Built-in constraints.** The objective may return `(f, g)` with `g <= 0`. Deb's feasibility rules are the default, and a penalty method is the alternative.
- **Reproducible.** The same seed gives the same result. The evaluation budget is never exceeded, and every improvement of the best solution is recorded with its evaluation count.
- **Fast when you need it.** Vectorized objectives get the whole population at once, and an executor evaluates solutions in parallel.
- **Multiple objectives.** NSGA-II, NSGA-III, MOEA/D, MOPSO and SPEA2 keep every non-dominated solution a run finds in `Result.front`.
- **Benchmarks and test problems.** 26 classic functions with optional shift and rotation, the CEC 2017 and CEC 2022 suites checked against the official C code, and engineering, combinatorial and allocation problems.
- **Experiments.** Run many algorithms on many problems, resume interrupted studies, and get statistical tests, LaTeX and Markdown tables, figures and an HTML report.

## Install

```text
pip install ypea
```

YPEA needs Python 3.12 or newer. The optional extras for plots and statistics are in [Getting started](getting-started.md).

## A 30-second example

Find 20 real numbers in [-10, 10] that minimize the sphere function:

```python
import ypea

problem = ypea.Problem(
    vars=ypea.Real("x", shape=20, lb=-10, ub=10),
    objective=lambda sol: ypea.benchmarks.sphere(sol.x),
    name="sphere",
)

result = ypea.GA(max_nfe=20_000).solve(problem, seed=1)

print(result.best.obj_value)
print(result.best.solution.x[:3])
```

```text
8.495166950680593e-12
[-5.93875260e-08  2.52175806e-06 -4.64273747e-07]
```

Any other algorithm solves the same problem:

```python
result = ypea.LSHADE(max_nfe=20_000).solve(problem, seed=1)
print(result.summary())
```

```text
L-SHADE on sphere
  best objective value: 4.58976e-08
  feasible: True (violation 0)
  evaluations: 20000, iterations: 250, time: 0.118 s, stopped by: max_nfe
```

## How it fits together

```mermaid
flowchart TB
    P["Problem: variables, objective, sense, constraints"] --> A["Algorithm: GA, PSO, DE, CMA-ES, NSGA-II, ..."]
    A -- "codes in [0, 1]" --> E["Evaluator: decodes, evaluates, counts, keeps the best"]
    E -- "values and violations" --> A
    C["Comparator: min or max, constraint rules, Pareto dominance"] -.- A
    E --> R["Result: best, front, history"]
    R --> X["Plots, experiments, statistics, tuning"]
```

You describe the problem, the algorithm searches codes in [0, 1] without seeing your variable types, and the evaluator decodes the codes, calls your objective, counts the evaluations and keeps the best solution.

Start with [Getting started](getting-started.md), then read the [user guide](guide/problems.md) or pick an [algorithm](algorithms/index.md).

## Citing

If you use YPEA in research, see [Citing](citing.md).

## License

MIT. The bundled benchmark and test problem data keep the terms of their sources (see [Benchmarks](guide/benchmarks.md) and [Test problems](guide/test-problems.md)).
