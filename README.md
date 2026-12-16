# YPEA: Yarpiz Evolutionary Algorithms for Python

![YPEA: Yarpiz Evolutionary Algorithms](https://smkalami.github.io/ypea-docs/assets/brand/ypea-hero.png)

[![PyPI](https://img.shields.io/pypi/v/ypea)](https://pypi.org/project/ypea/)
[![Python](https://img.shields.io/pypi/pyversions/ypea)](https://pypi.org/project/ypea/)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://smkalami.github.io/ypea-docs/)
[![CI](https://github.com/smkalami/ypea-python/actions/workflows/ci.yml/badge.svg)](https://github.com/smkalami/ypea-python/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24744973.svg)](https://doi.org/10.5281/zenodo.24744973)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Define your optimization problem once. Solve it with any of 30+ metaheuristics.**

Genetic algorithms, particle swarms, CMA-ES, L-SHADE, NSGA-II, ant colonies, tabu search and
more all take the same problem and return the same result. Switching methods is one line, so you
can find what works for your problem and compare methods fairly. YPEA is also available for MATLAB,
with the same features and names: [YPEA for MATLAB](https://github.com/smkalami/ypea).

### 📖 [Read the documentation](https://smkalami.github.io/ypea-docs/)

[Getting started](https://smkalami.github.io/ypea-docs/getting-started/) ·
[User guide](https://smkalami.github.io/ypea-docs/guide/problems/) ·
[All algorithms](https://smkalami.github.io/ypea-docs/algorithms/) ·
[Applications](https://smkalami.github.io/ypea-docs/applications/) ·
[Examples](https://github.com/smkalami/ypea-python/tree/main/examples) ·
[API reference](https://smkalami.github.io/ypea-docs/api/core/)

## Install

```
pip install ypea
```

Python 3.10 or newer, and NumPy is the only requirement. `pip install "ypea[all]"` adds plots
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
The [Getting started](https://smkalami.github.io/ypea-docs/getting-started/) page takes you from
here to your own problem in a few minutes.

## Why YPEA

- **One problem model for every algorithm.** Real, integer, binary, permutation, selection,
  partition and fixed sum variables are all encoded in [0, 1], so an algorithm made for real
  vectors also solves orders, selections and groupings. Only the three ant colony methods and
  GRASP, which build discrete solutions, do not take real and fixed sum variables.
  [Problems and variables](https://smkalami.github.io/ypea-docs/guide/problems/)
- **Constraints built in.** Return `(f, g)` and YPEA applies Deb's feasibility rules, or a
  penalty if you prefer. Equality constraints too.
  [Objectives and constraints](https://smkalami.github.io/ypea-docs/guide/objectives/)
- **Results you can trust.** The same seed gives the same result, the evaluation budget is never
  exceeded, and every improvement is recorded.
  [Results and plots](https://smkalami.github.io/ypea-docs/guide/results/)
- **Research ready.** Run many algorithms on many problems in parallel, resume interrupted
  studies, and get Wilcoxon, Friedman and Holm tests with LaTeX, Markdown and HTML tables.
  [Experiments and statistics](https://smkalami.github.io/ypea-docs/guide/experiments/)
- **Benchmarks included.** 26 classic functions with shift and rotation, and the CEC 2017 and
  CEC 2022 suites checked against the official C code.
  [Benchmarks](https://smkalami.github.io/ypea-docs/guide/benchmarks/)
- **Real problems included.** TSP, knapsack, QAP, vehicle routing, assignment, hub location and
  engineering design, with readers for the standard instance libraries.
  [Test problems](https://smkalami.github.io/ypea-docs/guide/test-problems/)
- **Worked applications.** Job shop scheduling, economic dispatch, PID tuning, portfolio selection,
  vehicle routing with time windows, supply chain design and system identification, each with
  the model, the code and an honest comparison against the best known result.
  [Applications](https://smkalami.github.io/ypea-docs/applications/)
- **Fits your workflow.** Vectorized objectives, parallel evaluation, callbacks, and ask and tell
  when your simulator drives the loop.
  [Ask and tell](https://smkalami.github.io/ypea-docs/guide/ask-tell/)
- **Tuning built in.** Find good settings for your problem with iterated racing.
  [Tuning](https://smkalami.github.io/ypea-docs/tuning/)

## The algorithms

More than 30 metaheuristics, three reference methods for comparisons (Hill Climbing, Nelder-Mead and Random Search), and two ways to combine them:

| Abbreviation | Full name | Python class | Family |
|---|---|---|---|
| GA | [Genetic Algorithm](https://smkalami.github.io/ypea-docs/algorithms/ga/) | `ypea.GA` | Evolutionary |
| DE | [Differential Evolution](https://smkalami.github.io/ypea-docs/algorithms/de/) | `ypea.DE` | Evolutionary |
| JADE | [Adaptive Differential Evolution with Optional External Archive](https://smkalami.github.io/ypea-docs/algorithms/jade/) | `ypea.JADE` | Evolutionary |
| SHADE | [Success-History Based Adaptive Differential Evolution](https://smkalami.github.io/ypea-docs/algorithms/shade/) | `ypea.SHADE` | Evolutionary |
| L-SHADE | [SHADE with Linear Population Size Reduction](https://smkalami.github.io/ypea-docs/algorithms/lshade/) | `ypea.LSHADE` | Evolutionary |
| CMA-ES | [Covariance Matrix Adaptation Evolution Strategy](https://smkalami.github.io/ypea-docs/algorithms/cmaes/) | `ypea.CMAES` | Evolutionary |
| IPOP-CMA-ES | [CMA-ES with Restarts and Increasing Population Size](https://smkalami.github.io/ypea-docs/algorithms/ipop-cmaes/) | `ypea.IPOPCMAES` | Evolutionary |
| BBO | [Biogeography-Based Optimization](https://smkalami.github.io/ypea-docs/algorithms/bbo/) | `ypea.BBO` | Evolutionary |
| CA | [Cultural Algorithm](https://smkalami.github.io/ypea-docs/algorithms/ca/) | `ypea.CA` | Evolutionary |
| ICA | [Imperialist Competitive Algorithm](https://smkalami.github.io/ypea-docs/algorithms/ica/) | `ypea.ICA` | Evolutionary |
| IWO | [Invasive Weed Optimization](https://smkalami.github.io/ypea-docs/algorithms/iwo/) | `ypea.IWO` | Evolutionary |
| HS | [Harmony Search](https://smkalami.github.io/ypea-docs/algorithms/hs/) | `ypea.HS` | Evolutionary |
| TLBO | [Teaching-Learning-Based Optimization](https://smkalami.github.io/ypea-docs/algorithms/tlbo/) | `ypea.TLBO` | Evolutionary |
| PSO | [Particle Swarm Optimization](https://smkalami.github.io/ypea-docs/algorithms/pso/) | `ypea.PSO` | Swarm intelligence |
| ABC | [Artificial Bee Colony](https://smkalami.github.io/ypea-docs/algorithms/abc/) | `ypea.ABC` | Swarm intelligence |
| BA | [Bees Algorithm](https://smkalami.github.io/ypea-docs/algorithms/ba/) | `ypea.BA` | Swarm intelligence |
| FA | [Firefly Algorithm](https://smkalami.github.io/ypea-docs/algorithms/fa/) | `ypea.FA` | Swarm intelligence |
| ACOR | [Ant Colony Optimization for Continuous Domains](https://smkalami.github.io/ypea-docs/algorithms/acor/) | `ypea.ACOR` | Swarm intelligence |
| AS | [Ant System (with Elitist and Rank-Based AS)](https://smkalami.github.io/ypea-docs/algorithms/ant-system/) | `ypea.AntSystem` | Ant colonies (discrete problems) |
| ACS | [Ant Colony System](https://smkalami.github.io/ypea-docs/algorithms/ant-colony-system/) | `ypea.AntColonySystem` | Ant colonies (discrete problems) |
| MMAS | [MAX-MIN Ant System](https://smkalami.github.io/ypea-docs/algorithms/max-min-ant-system/) | `ypea.MaxMinAntSystem` | Ant colonies (discrete problems) |
| HC | [Hill Climbing](https://smkalami.github.io/ypea-docs/algorithms/hill-climbing/) | `ypea.HillClimbing` | Reference methods |
| TS | [Tabu Search](https://smkalami.github.io/ypea-docs/algorithms/tabu-search/) | `ypea.TabuSearch` | Local search |
| VNS | [Variable Neighborhood Search](https://smkalami.github.io/ypea-docs/algorithms/vns/) | `ypea.VNS` | Local search |
| ILS | [Iterated Local Search](https://smkalami.github.io/ypea-docs/algorithms/ils/) | `ypea.ILS` | Local search |
| GRASP | [Greedy Randomized Adaptive Search Procedure](https://smkalami.github.io/ypea-docs/algorithms/grasp/) | `ypea.GRASP` | Local search |
| SA | [Simulated Annealing](https://smkalami.github.io/ypea-docs/algorithms/sa/) | `ypea.SA` | Local search |
| NSGA-II | [Non-dominated Sorting Genetic Algorithm II](https://smkalami.github.io/ypea-docs/algorithms/nsga2/) | `ypea.NSGAII` | Multiple objectives |
| NSGA-III | [Non-dominated Sorting Genetic Algorithm III](https://smkalami.github.io/ypea-docs/algorithms/nsga3/) | `ypea.NSGAIII` | Multiple objectives |
| MOEA/D | [Multi-Objective Evolutionary Algorithm Based on Decomposition](https://smkalami.github.io/ypea-docs/algorithms/moead/) | `ypea.MOEAD` | Multiple objectives |
| MOPSO | [Multi-Objective Particle Swarm Optimization](https://smkalami.github.io/ypea-docs/algorithms/mopso/) | `ypea.MOPSO` | Multiple objectives |
| SPEA2 | [Strength Pareto Evolutionary Algorithm 2](https://smkalami.github.io/ypea-docs/algorithms/spea2/) | `ypea.SPEA2` | Multiple objectives |
| RS | [Random Search](https://smkalami.github.io/ypea-docs/algorithms/random-search/) | `ypea.RandomSearch` | Reference methods |
| NM | [Nelder-Mead Simplex](https://smkalami.github.io/ypea-docs/algorithms/nelder-mead/) | `ypea.NelderMead` | Reference methods |
| Sequence | [Several algorithms one after another on one budget](https://smkalami.github.io/ypea-docs/algorithms/sequence/) | `ypea.Sequence` | Hybrids |
| Memetic | [Local search inside any population algorithm](https://smkalami.github.io/ypea-docs/algorithms/memetic/) | `local_search=` setting | Hybrids |

Each algorithm page explains the method, lists its settings with their sources, and shows a run
with real output. Not sure where to start? See
[choosing an algorithm](https://smkalami.github.io/ypea-docs/algorithms/).

## Where to find what

| I want to | Go to |
|---|---|
| Solve my first problem | [Getting started](https://smkalami.github.io/ypea-docs/getting-started/) |
| Model integers, tours, selections or groups | [Problems and variables](https://smkalami.github.io/ypea-docs/guide/problems/) |
| Add constraints | [Objectives and constraints](https://smkalami.github.io/ypea-docs/guide/objectives/) |
| Optimize several objectives | [Multiple objectives](https://smkalami.github.io/ypea-docs/guide/multi-objective/) |
| Compare algorithms for a paper | [Experiments and statistics](https://smkalami.github.io/ypea-docs/guide/experiments/) |
| Plot convergence and fronts | [Results and plots](https://smkalami.github.io/ypea-docs/guide/results/) |
| Use my own simulator | [Ask and tell](https://smkalami.github.io/ypea-docs/guide/ask-tell/) |
| See real problems solved step by step | [Applications](https://smkalami.github.io/ypea-docs/applications/) |
| See complete scripts | [examples folder](https://github.com/smkalami/ypea-python/tree/main/examples) |
| See what changed | [Changelog](https://smkalami.github.io/ypea-docs/changelog/) |

## Background

YPEA started in 2020 as a [MATLAB toolbox](https://github.com/smkalami/ypea), used in teaching
and research. This Python library is its redesign, with every known defect fixed and each algorithm
checked against its paper. Version 2.0 of the MATLAB toolbox is a port of this library, so both
languages share one design and one [documentation](https://smkalami.github.io/ypea-docs/).
Coming from the original MATLAB toolbox (version 1.1)? Read the
[changes from the original toolbox](https://smkalami.github.io/ypea-docs/changes/).

## The YPEA ecosystem

YPEA is a set of separate projects that share one design. Each has its own releases.

| Project | Links |
|---|---|
| YPEA for Python, the library | [GitHub](https://github.com/smkalami/ypea-python), [PyPI](https://pypi.org/project/ypea/), DOI [10.5281/zenodo.24744973](https://doi.org/10.5281/zenodo.24744973) |
| YPEA for MATLAB, the toolbox | [GitHub](https://github.com/smkalami/ypea), DOI [10.5281/zenodo.24840979](https://doi.org/10.5281/zenodo.24840979) |
| YPEA Studio, the browser app | [ypea.yarpiz.com](https://ypea.yarpiz.com/), [GitHub](https://github.com/smkalami/ypea-studio), DOI [10.5281/zenodo.25031349](https://doi.org/10.5281/zenodo.25031349) |
| Documentation for Python and MATLAB | [smkalami.github.io/ypea-docs](https://smkalami.github.io/ypea-docs/) |

Each DOI covers all versions of its project.

## Author

YPEA was created and is maintained by Mostapha Kalami Heris
([ORCID](https://orcid.org/0000-0002-2425-3796), [Yarpiz](https://yarpiz.com)).
Follow him on [GitHub](https://github.com/smkalami), [LinkedIn](https://linkedin.com/in/smkalami), [X](https://x.com/smkalami).

## Citing

If YPEA helps your research, please cite it (see `CITATION.cff`):

Mostapha Kalami Heris, YPEA: Yarpiz Evolutionary Algorithms for Python, version 1.2.0, 2026. https://doi.org/10.5281/zenodo.24744973

[Citing](https://smkalami.github.io/ypea-docs/citing/) also gives the citation of the original
toolbox.

## License

MIT

MATLAB is a registered trademark of The MathWorks, Inc.
