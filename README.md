# YPEA: Yarpiz Evolutionary Algorithms for Python

[![PyPI](https://img.shields.io/pypi/v/ypea)](https://pypi.org/project/ypea/)
[![Python](https://img.shields.io/pypi/pyversions/ypea)](https://pypi.org/project/ypea/)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://smkalami.github.io/ypea-python/)
[![CI](https://github.com/smkalami/ypea-python/actions/workflows/ci.yml/badge.svg)](https://github.com/smkalami/ypea-python/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24744973.svg)](https://doi.org/10.5281/zenodo.24744973)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Define your optimization problem once. Solve it with any of 34 metaheuristics.**

Genetic algorithms, particle swarms, CMA-ES, L-SHADE, NSGA-II, ant colonies, tabu search and
more all take the same problem and return the same result. Switching methods is one line, so you
can find what works for your problem and compare methods fairly.

### 📖 [Read the documentation](https://smkalami.github.io/ypea-python/)

[Getting started](https://smkalami.github.io/ypea-python/getting-started/) ·
[User guide](https://smkalami.github.io/ypea-python/guide/problems/) ·
[All algorithms](https://smkalami.github.io/ypea-python/algorithms/) ·
[Applications](https://smkalami.github.io/ypea-python/applications/) ·
[Examples](https://github.com/smkalami/ypea-python/tree/main/examples) ·
[API reference](https://smkalami.github.io/ypea-python/api/core/)

## Install

```
pip install ypea
```

Python 3.12 or newer, and NumPy is the only requirement. `pip install "ypea[all]"` adds plots
(matplotlib) and statistical tests (SciPy).

## A first run

Find 20 numbers in [-10, 10] that minimize the sphere function:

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

Want another method? Replace `ypea.GA` with `ypea.LSHADE`, `ypea.PSO`, `ypea.CMAES` or any other.
The [Getting started](https://smkalami.github.io/ypea-python/getting-started/) page takes you from
here to your own problem in a few minutes.

## Why YPEA

- **Every algorithm solves every problem.** Real, integer, binary, permutation, selection,
  partition and fixed sum variables work with all 34 algorithms.
  [Problems and variables](https://smkalami.github.io/ypea-python/guide/problems/)
- **Constraints built in.** Return `(f, g)` and YPEA applies Deb's feasibility rules, or a
  penalty if you prefer. Equality constraints too.
  [Objectives and constraints](https://smkalami.github.io/ypea-python/guide/objectives/)
- **Results you can trust.** The same seed gives the same result, the evaluation budget is never
  exceeded, and every improvement is recorded.
  [Results and plots](https://smkalami.github.io/ypea-python/guide/results/)
- **Research ready.** Run many algorithms on many problems in parallel, resume interrupted
  studies, and get Wilcoxon, Friedman and Holm tests with LaTeX, Markdown and HTML tables.
  [Experiments and statistics](https://smkalami.github.io/ypea-python/guide/experiments/)
- **Benchmarks included.** 26 classic functions with shift and rotation, and the CEC 2017 and
  CEC 2022 suites checked against the official C code.
  [Benchmarks](https://smkalami.github.io/ypea-python/guide/benchmarks/)
- **Real problems included.** TSP, knapsack, QAP, vehicle routing, assignment, hub location and
  engineering design, with readers for the standard instance libraries.
  [Test problems](https://smkalami.github.io/ypea-python/guide/test-problems/)
- **Worked applications.** Job shop scheduling, economic dispatch, PID tuning, portfolio selection,
  vehicle routing with time windows, supply chain design and system identification, each with
  the model, the code and an honest comparison against the best known result.
  [Applications](https://smkalami.github.io/ypea-python/applications/)
- **Fits your workflow.** Vectorized objectives, parallel evaluation, callbacks, and ask and tell
  when your simulator drives the loop.
  [Ask and tell](https://smkalami.github.io/ypea-python/guide/ask-tell/)
- **Tuning built in.** Find good settings for your problem with iterated racing.
  [Tuning](https://smkalami.github.io/ypea-python/tuning/)

## The algorithms

All 34 algorithms, plus two ways to combine them:

| Abbreviation | Full name | Python class | Family |
|---|---|---|---|
| GA | [Genetic Algorithm](https://smkalami.github.io/ypea-python/algorithms/ga/) | `ypea.GA` | Evolutionary |
| DE | [Differential Evolution](https://smkalami.github.io/ypea-python/algorithms/de/) | `ypea.DE` | Evolutionary |
| JADE | [Adaptive Differential Evolution with Optional External Archive](https://smkalami.github.io/ypea-python/algorithms/jade/) | `ypea.JADE` | Evolutionary |
| SHADE | [Success-History Based Adaptive Differential Evolution](https://smkalami.github.io/ypea-python/algorithms/shade/) | `ypea.SHADE` | Evolutionary |
| L-SHADE | [SHADE with Linear Population Size Reduction](https://smkalami.github.io/ypea-python/algorithms/lshade/) | `ypea.LSHADE` | Evolutionary |
| CMA-ES | [Covariance Matrix Adaptation Evolution Strategy](https://smkalami.github.io/ypea-python/algorithms/cmaes/) | `ypea.CMAES` | Evolutionary |
| IPOP-CMA-ES | [CMA-ES with Restarts and Increasing Population Size](https://smkalami.github.io/ypea-python/algorithms/ipop-cmaes/) | `ypea.IPOPCMAES` | Evolutionary |
| BBO | [Biogeography-Based Optimization](https://smkalami.github.io/ypea-python/algorithms/bbo/) | `ypea.BBO` | Evolutionary |
| CA | [Cultural Algorithm](https://smkalami.github.io/ypea-python/algorithms/ca/) | `ypea.CA` | Evolutionary |
| ICA | [Imperialist Competitive Algorithm](https://smkalami.github.io/ypea-python/algorithms/ica/) | `ypea.ICA` | Evolutionary |
| IWO | [Invasive Weed Optimization](https://smkalami.github.io/ypea-python/algorithms/iwo/) | `ypea.IWO` | Evolutionary |
| HS | [Harmony Search](https://smkalami.github.io/ypea-python/algorithms/hs/) | `ypea.HS` | Evolutionary |
| TLBO | [Teaching-Learning-Based Optimization](https://smkalami.github.io/ypea-python/algorithms/tlbo/) | `ypea.TLBO` | Evolutionary |
| PSO | [Particle Swarm Optimization](https://smkalami.github.io/ypea-python/algorithms/pso/) | `ypea.PSO` | Swarm intelligence |
| ABC | [Artificial Bee Colony](https://smkalami.github.io/ypea-python/algorithms/abc/) | `ypea.ABC` | Swarm intelligence |
| BA | [Bees Algorithm](https://smkalami.github.io/ypea-python/algorithms/ba/) | `ypea.BA` | Swarm intelligence |
| FA | [Firefly Algorithm](https://smkalami.github.io/ypea-python/algorithms/fa/) | `ypea.FA` | Swarm intelligence |
| ACOR | [Ant Colony Optimization for Continuous Domains](https://smkalami.github.io/ypea-python/algorithms/acor/) | `ypea.ACOR` | Swarm intelligence |
| AS | [Ant System (with Elitist and Rank-Based AS)](https://smkalami.github.io/ypea-python/algorithms/ant-system/) | `ypea.AntSystem` | Ant colonies (discrete problems) |
| ACS | [Ant Colony System](https://smkalami.github.io/ypea-python/algorithms/ant-colony-system/) | `ypea.AntColonySystem` | Ant colonies (discrete problems) |
| MMAS | [MAX-MIN Ant System](https://smkalami.github.io/ypea-python/algorithms/max-min-ant-system/) | `ypea.MaxMinAntSystem` | Ant colonies (discrete problems) |
| HC | [Hill Climbing](https://smkalami.github.io/ypea-python/algorithms/hill-climbing/) | `ypea.HillClimbing` | Local search |
| TS | [Tabu Search](https://smkalami.github.io/ypea-python/algorithms/tabu-search/) | `ypea.TabuSearch` | Local search |
| VNS | [Variable Neighborhood Search](https://smkalami.github.io/ypea-python/algorithms/vns/) | `ypea.VNS` | Local search |
| ILS | [Iterated Local Search](https://smkalami.github.io/ypea-python/algorithms/ils/) | `ypea.ILS` | Local search |
| GRASP | [Greedy Randomized Adaptive Search Procedure](https://smkalami.github.io/ypea-python/algorithms/grasp/) | `ypea.GRASP` | Local search |
| SA | [Simulated Annealing](https://smkalami.github.io/ypea-python/algorithms/sa/) | `ypea.SA` | Local search |
| NSGA-II | [Non-dominated Sorting Genetic Algorithm II](https://smkalami.github.io/ypea-python/algorithms/nsga2/) | `ypea.NSGAII` | Multiple objectives |
| NSGA-III | [Non-dominated Sorting Genetic Algorithm III](https://smkalami.github.io/ypea-python/algorithms/nsga3/) | `ypea.NSGAIII` | Multiple objectives |
| MOEA/D | [Multi-Objective Evolutionary Algorithm Based on Decomposition](https://smkalami.github.io/ypea-python/algorithms/moead/) | `ypea.MOEAD` | Multiple objectives |
| MOPSO | [Multi-Objective Particle Swarm Optimization](https://smkalami.github.io/ypea-python/algorithms/mopso/) | `ypea.MOPSO` | Multiple objectives |
| SPEA2 | [Strength Pareto Evolutionary Algorithm 2](https://smkalami.github.io/ypea-python/algorithms/spea2/) | `ypea.SPEA2` | Multiple objectives |
| RS | [Random Search](https://smkalami.github.io/ypea-python/algorithms/random-search/) | `ypea.RandomSearch` | Reference methods |
| NM | [Nelder-Mead Simplex](https://smkalami.github.io/ypea-python/algorithms/nelder-mead/) | `ypea.NelderMead` | Reference methods |
| Sequence | [Several algorithms one after another on one budget](https://smkalami.github.io/ypea-python/algorithms/sequence/) | `ypea.Sequence` | Hybrids |
| Memetic | [Local search inside any population algorithm](https://smkalami.github.io/ypea-python/algorithms/memetic/) | `local_search=` setting | Hybrids |

Each algorithm page explains the method, lists its settings with their sources, and shows a run
with real output. Not sure where to start? See
[choosing an algorithm](https://smkalami.github.io/ypea-python/algorithms/).

## Where to find what

| I want to | Go to |
|---|---|
| Solve my first problem | [Getting started](https://smkalami.github.io/ypea-python/getting-started/) |
| Model integers, tours, selections or groups | [Problems and variables](https://smkalami.github.io/ypea-python/guide/problems/) |
| Add constraints | [Objectives and constraints](https://smkalami.github.io/ypea-python/guide/objectives/) |
| Optimize several objectives | [Multiple objectives](https://smkalami.github.io/ypea-python/guide/multi-objective/) |
| Compare algorithms for a paper | [Experiments and statistics](https://smkalami.github.io/ypea-python/guide/experiments/) |
| Plot convergence and fronts | [Results and plots](https://smkalami.github.io/ypea-python/guide/results/) |
| Use my own simulator | [Ask and tell](https://smkalami.github.io/ypea-python/guide/ask-tell/) |
| See real problems solved step by step | [Applications](https://smkalami.github.io/ypea-python/applications/) |
| See complete scripts | [examples folder](https://github.com/smkalami/ypea-python/tree/main/examples) |
| See what changed | [Changelog](https://smkalami.github.io/ypea-python/changelog/) |

## Background

YPEA started years ago as a [MATLAB toolbox](https://github.com/smkalami/ypea), used in teaching
and research. This Python version replaces it: redesigned, with every known defect fixed and each
algorithm checked against its paper. Coming from the original? Read the
[changes from the original toolbox](https://smkalami.github.io/ypea-python/changes/).

## Citing

If YPEA helps your research, please cite it (see `CITATION.cff`):

Mostapha Kalami Heris, YPEA: Yarpiz Evolutionary Algorithms for Python, version 0.11.0, 2026. https://doi.org/10.5281/zenodo.24744973

[Citing](https://smkalami.github.io/ypea-python/citing/) also gives the citation of the original
toolbox.

## License

MIT

MATLAB is a registered trademark of The MathWorks, Inc.
