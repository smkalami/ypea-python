# Experiments and statistics

An experiment runs several algorithms on several problems, many times each, and compares them with tables, statistical tests and figures. `ypea.Experiment` runs and stores the runs, and `ypea.Report` analyzes them.

Statistical tests need SciPy (`pip install "ypea[stats]"`) and figures need matplotlib (`pip install "ypea[plot]"`). Without SciPy, the tables still have the statistics and the Friedman ranks.

## Running an experiment

This example compares DE, PSO and L-SHADE on three CEC 2017 functions in 10 dimensions (see [Benchmarks](benchmarks.md#cec-2017)), with 5 runs of 3000 evaluations each. An *evaluation* is one call of the objective function on one solution. The runs are saved in the folder `results/cec2017`:

```python
import ypea
from ypea.experiment import Experiment

problems = ypea.benchmarks.cec2017(10, functions=[1, 5, 11])
algorithms = {
    "DE": ypea.DE(),
    "PSO": ypea.PSO(),
    "L-SHADE": ypea.LSHADE(),
}

exp = Experiment(
    algorithms,
    problems,
    runs=5,
    max_nfe=3_000,
    seed=2026,
    output="results/cec2017",
)
exp.run()
```

| Argument | Meaning |
|---|---|
| `algorithms` | a dict from label to algorithm, or a list (labeled by their short names) |
| `problems` | a list of problems with unique names |
| `runs` | runs of each algorithm on each problem (30 by default) |
| `max_nfe`, `max_iter` | the budget of every run. If either is given, it replaces the limits of every algorithm (on a copy). |
| `seed` | the base seed |
| `seeds` | `"numpy"` (default) or `"studio"`, see below |
| `n_jobs` | worker processes. The results are the same for any value. |
| `output` | a folder for the run files, or None to keep the runs in memory |
| `checkpoints` | fractions of `max_nfe` at which the best value and the error are recorded. The default is the CEC 2017 rule: 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, ..., 1.0. |

With `n_jobs > 1` the problems must be picklable. Every ready-made problem is, and your own objectives must be top-level functions, not lambdas. On Windows and macOS, put the script under `if __name__ == "__main__":`.

### Seeds

Each run has its own seed, so a result does not depend on `n_jobs` or on which algorithms and problems are included:

- `seeds="numpy"`: every run gets an independent random stream, derived from the seed, the label, the problem name and the run number.
- `seeds="studio"`: run `i` uses the [Studio generator](algorithms.md#the-studio-generator) with the seed `ypea.derive_seed(seed, i)`, so run `i` gets the same seed for every algorithm and problem.

### Resuming

The output folder holds `metadata.json` and one file per run, `runs/<label>/<problem>/run_<i>.json`. `run()` skips every run already stored with the same settings, problem, budget and seeds, and the same model. The model is recognized by its variables, bounds, sense and optimum and by the objective's values at three fixed points, so a change to the objective or the data it reads runs the experiment again even under the same problem name. (A noisy objective is recognized by its structure only, so it still resumes.) So an interrupted experiment continues where it stopped, added runs or problems run alone, and a run whose settings or model changed runs again. After the first example, this call runs only the sixth run of each algorithm and problem:

```python
import ypea
from ypea.experiment import Experiment

problems = ypea.benchmarks.cec2017(10, functions=[1, 5, 11])
algorithms = {
    "DE": ypea.DE(),
    "PSO": ypea.PSO(),
    "L-SHADE": ypea.LSHADE(),
}

exp = Experiment(
    algorithms,
    problems,
    runs=6,
    max_nfe=3_000,
    seed=2026,
    output="results/cec2017",
)
exp.run()  # runs 0 to 4 are read from the folder, run 5 is new
```

## Reports

`exp.report()` gives a `Report` of the runs, and `ypea.Report.load(folder)` reads the same report later from the output folder. `report.table()` compares the algorithms. The value of a single-objective run is that of its best feasible solution, and a run that found no feasible solution counts as the worst: it loses every comparison, and the table adds a "Feasible" row with the count for that problem. This example repeats the experiment of the first example (the stored runs are read, not run again) and prints its table:

```python
import ypea
from ypea.experiment import Experiment

problems = ypea.benchmarks.cec2017(10, functions=[1, 5, 11])
algorithms = {
    "DE": ypea.DE(),
    "PSO": ypea.PSO(),
    "L-SHADE": ypea.LSHADE(),
}

exp = Experiment(
    algorithms,
    problems,
    runs=5,
    max_nfe=3_000,
    seed=2026,
    output="results/cec2017",
)
exp.run()

report = ypea.Report.load("results/cec2017")
report.zero_below = 1e-8  # the CEC rule: errors below 1e-8 count as 0
table = report.table(stat="mean", baseline="L-SHADE")
print(table)
```

```text
| Problem | Statistic | DE | PSO | L-SHADE |
|:---|:---|---:|---:|---:|
| cec2017_f1_d10 | Mean | 6.765e+08 − | 2.399e+07 − | **1.344e+07** |
|  | Std | 1.487e+08 | 6.998e+06 | 5.013e+06 |
|  | Best | 5.494e+08 | 1.513e+07 | **6.283e+06** |
|  | Worst | 9.195e+08 | 3.380e+07 | **1.988e+07** |
|  | Median | 6.469e+08 | 2.494e+07 | **1.480e+07** |
| cec2017_f5_d10 | Mean | 6.063e+01 − | 4.160e+01 = | **2.816e+01** |
|  | Std | 4.985e+00 | 9.776e+00 | 1.081e+01 |
|  | Best | 5.570e+01 | 3.198e+01 | **1.229e+01** |
|  | Worst | 6.706e+01 | 5.712e+01 | **4.158e+01** |
|  | Median | 5.916e+01 | 3.804e+01 | **3.035e+01** |
| cec2017_f11_d10 | Mean | 1.137e+02 − | 7.046e+01 = | **3.391e+01** |
|  | Std | 7.575e+00 | 8.080e+01 | 6.973e+00 |
|  | Best | 1.037e+02 | **2.388e+01** | 2.904e+01 |
|  | Worst | 1.240e+02 | 2.138e+02 | **4.532e+01** |
|  | Median | 1.125e+02 | 3.940e+01 | **2.981e+01** |
| +/=/− | vs L-SHADE | 0/0/3 | 0/2/1 | control |
| Friedman | Avg. rank | 3.00 | 2.00 | **1.00** |
|  | Holm APV | 0.0286 | 0.221 | control |

Wilcoxon rank sum test against L-SHADE at alpha = 0.05: + better, = no significant difference, − worse.
Friedman test on the mean error over 3 problems: chi2 = 6, p = 0.0498. Post hoc z test against L-SHADE with Holm adjusted p values (Derrac et al. 2011).
With 3 problems, the p values of the Friedman test are rough: use about 10 problems or more for a ranking.
```

The table is Markdown text. For every problem, it has the mean, standard deviation, best, worst and median of the final error over the runs, with the best of each row in bold. The marks after the means and the last three rows come from the statistical tests explained below. Here L-SHADE has the lowest mean error on all three problems, so it ranks first. This tiny example only shows the format: a real study needs more runs and the full budget.

The `metric` is the error `abs(f - optimum)` by default (`metric="error"`), or the objective value on problems without a known optimum. `metric="obj_value"` always uses the objective value.

### Statistical tests

Random algorithms give a different result in every run, so a lower mean can be luck. The tests check whether a difference is larger than chance would explain. They follow Derrac, Garcia, Molina and Herrera (2011):

- **Wilcoxon rank sum test** of each algorithm against the control on each problem, at `alpha=0.05`. It compares the final values of the runs of two algorithms. `+` means significantly better than the control, `=` no significant difference, `−` significantly worse, and the `+/=/−` row counts them. The control is `baseline`, or else the algorithm with the best Friedman rank. `test=None` turns the test off.
- **Friedman test** over the problems on the chosen statistic (`stat`, the mean by default). On each problem the algorithms are ranked 1, 2, 3 and so on, and the *Friedman rank* of an algorithm is its average rank over the problems (lower is better). The test gives a p value (the notes also give the Iman and Davenport version when it is defined): a small p value means the algorithms really differ.
- **Post hoc test**: each algorithm against the control, with Holm adjusted p values (APV). An APV below `alpha` means the algorithm differs significantly from the control over all problems.

`table.data` holds the numbers, for example `table.data["friedman"]["ranks"]`. `report.values(label, problem)` gives the final values of the runs, and `report.curves(label, problem)` the best value of every run along the evaluations.

### Comparing every pair

The table above compares each algorithm with one control. When no algorithm is the control, `report.pairwise(problem)` compares every pair on one problem:

```python
import ypea
from ypea.experiment import Experiment

problems = ypea.benchmarks.cec2017(10, functions=[1, 5, 11])
algorithms = {
    "DE": ypea.DE(),
    "PSO": ypea.PSO(),
    "L-SHADE": ypea.LSHADE(),
}

exp = Experiment(
    algorithms,
    problems,
    runs=5,
    max_nfe=3_000,
    seed=2026,
    output="results/cec2017",
)
exp.run()
report = exp.report()

print(report.pairwise("cec2017_f5_d10"))
```

```text
| A | B | p | Holm p | A12 | Effect | Better |
|:---|:---|---:|---:|---:|---:|---:|
| DE | PSO | 0.0317 | 0.0635 | 0.08 | large | no difference |
| DE | L-SHADE | 0.00794 | 0.0238 | 0.00 | large | L-SHADE |
| PSO | L-SHADE | 0.0952 | 0.0952 | 0.16 | large | no difference |

cec2017_f5_d10: Kruskal-Wallis test over 3 algorithms: H = 9.74, p = 0.00767.
Wilcoxon rank sum test of each pair, with Holm adjusted p values over the 3 pairs. Better: the algorithm that is significantly better at alpha = 0.05.
A12: the chance that a run of A beats a run of B (Vargha and Delaney 2000), 0.5 means no difference.
```

- **Kruskal-Wallis test** over all algorithms: a small p value means that at least one algorithm differs from the others on this problem.
- **p** is the Wilcoxon rank sum test of the pair, and **Holm p** corrects it for the number of pairs. Testing many pairs finds some "significant" differences by chance, and the correction guards against that. Here the first pair is below 0.05 alone, but not after the correction.
- **A12** is an effect size (Vargha and Delaney 2000): the chance that a random run of A beats a random run of B. 0.5 means no difference, 0 that B always wins and 1 that A always wins. A p value says whether a difference is real, and A12 says how large it is. The label is negligible, small (from 0.56 or 0.44), medium (from 0.64 or 0.36) or large (from 0.71 or 0.29).

With 5 runs the effects look large while most tests stay undecided. Use 20 runs or more for a real comparison.

### Reaching a target

A table of final values says how good the results are at the end of the budget. A fixed-target analysis asks the other question: how many evaluations does an algorithm need to reach a given quality? `report.fixed_target(target)` counts the runs that reached the target and gives the expected running time (ERT):

```python
import ypea
from ypea.experiment import Experiment

problems = ypea.benchmarks.cec2017(10, functions=[1, 5, 11])
algorithms = {
    "DE": ypea.DE(),
    "PSO": ypea.PSO(),
    "L-SHADE": ypea.LSHADE(),
}

exp = Experiment(
    algorithms,
    problems,
    runs=5,
    max_nfe=3_000,
    seed=2026,
    output="results/cec2017",
)
exp.run()
report = exp.report()

table = report.fixed_target(100.0)
print(table)
print(report.evals_to_target("L-SHADE", "cec2017_f5_d10", 100.0))
```

```text
| Problem | Statistic | DE | PSO | L-SHADE |
|:---|:---|---:|---:|---:|
| cec2017_f1_d10 | Success | 0 of 5 | 0 of 5 | 0 of 5 |
|  | ERT | n/a | n/a | n/a |
| cec2017_f5_d10 | Success | 5 of 5 | 5 of 5 | 5 of 5 |
|  | ERT | 754.6 | **332.4** | 415.2 |
| cec2017_f11_d10 | Success | 0 of 5 | 4 of 5 | 5 of 5 |
|  | ERT | n/a | **2316** | 2710 |

Success: the runs that reached the target error of 100.
ERT: the expected running time, the evaluations of all runs divided by the number of runs that reached the target (Auger and Hansen 2005). Lower is better, and n/a means that no run reached it.

[428. 655. 246. 362. 385.]
```

The ERT estimates how many evaluations it takes to reach the target once, when a failed run is followed by a new one. On the last problem PSO has the lower ERT although one of its runs failed, because its successful runs were fast. `target` is one number for all problems, or a dict from problem name to number. `evals_to_target` gives the evaluations of each run (infinite for a run that never reached the target), and `report.plot_ecdf(problem, target)` draws the share of runs that reached it against the evaluations. With one objective only feasible solutions count. With several objectives the target is an IGD or a hypervolume, checked at the checkpoints.

### Exporting tables

Each table can be saved as CSV, Markdown, LaTeX or HTML:

```python
import ypea
from ypea.experiment import Experiment

problems = ypea.benchmarks.cec2017(10, functions=[1, 5, 11])
algorithms = {
    "DE": ypea.DE(),
    "PSO": ypea.PSO(),
    "L-SHADE": ypea.LSHADE(),
}

exp = Experiment(
    algorithms,
    problems,
    runs=5,
    max_nfe=3_000,
    seed=2026,
    output="results/cec2017",
)
exp.run()
report = exp.report()
table = report.table(baseline="L-SHADE")

table.to_csv("results/cec2017/table.csv")
table.to_markdown("results/cec2017/table.md")
table.to_latex(
    "results/cec2017/table.tex",
    caption="Mean error on CEC 2017, D = 10",
    label="tab:cec",
)
table.to_html("results/cec2017/table.html")
```

Each method also returns the text. The LaTeX table needs `\usepackage{booktabs}`, and `to_dataframe()` gives a pandas DataFrame if pandas is installed.

### Figures and the HTML report

The report draws three figures: the convergence of each algorithm on one problem, a box plot of the final errors, and the Friedman ranks. `save_html` writes one self-contained page with the settings, the table and every figure:

```python
import matplotlib.pyplot as plt
import ypea
from ypea.experiment import Experiment

problems = ypea.benchmarks.cec2017(10, functions=[1, 5, 11])
algorithms = {
    "DE": ypea.DE(),
    "PSO": ypea.PSO(),
    "L-SHADE": ypea.LSHADE(),
}

exp = Experiment(
    algorithms,
    problems,
    runs=5,
    max_nfe=3_000,
    seed=2026,
    output="results/cec2017",
)
exp.run()
report = exp.report()

ax = report.plot_convergence("cec2017_f5_d10")  # median and 25 to 75 percent band
ax.figure.savefig("results/cec2017/convergence_f5.pdf")
plt.close(ax.figure)

ax = report.plot_box("cec2017_f5_d10")  # final errors
ax = report.plot_ranks()  # Friedman ranks
plt.close("all")

path = report.save_html()  # results/cec2017/report.html
```

The figures fit one column of a paper (3.5 by 2.6 inches, 8 point text).

<figure markdown="span">
  ![Convergence band, box plot and rank bars of a small experiment](../assets/figures/experiment.svg)
  <figcaption>The three report figures for a small experiment (DE, PSO and CMA-ES with default settings, shifted Rastrigin and Rosenbrock in 10 dimensions, 10 runs of 10 000 evaluations): <code>plot_convergence</code> and <code>plot_box</code> for Rastrigin (top), and <code>plot_ranks</code> over both problems (bottom). The ranks use each algorithm's mean final error on each problem, so PSO and CMA-ES can tie overall.</figcaption>
</figure>

## Parameter sweeps

`Experiment.sweep` runs one algorithm with every combination of the given values. Each combination becomes one algorithm of the experiment, labeled by its settings. Here DE runs with two crossover probabilities and two values of `beta_max`, which gives four settings:

```python
import ypea
from ypea.experiment import Experiment

problems = ypea.benchmarks.cec2017(10, functions=[1, 5])
values = {
    "crossover_prob": [0.1, 0.9],
    "beta_max": [0.7, 0.9],
}

sweep = Experiment.sweep(
    ypea.DE,
    values,
    problems,
    runs=3,
    max_nfe=2_000,
)
print(list(sweep.algorithms))

sweep.run()
report = sweep.report()
```

```text
['DE(crossover_prob=0.1, beta_max=0.7)', 'DE(crossover_prob=0.1, beta_max=0.9)', 'DE(crossover_prob=0.9, beta_max=0.7)', 'DE(crossover_prob=0.9, beta_max=0.9)']
```

For automatic tuning with racing, see [Tuning](../tuning.md).

## Several objectives

Experiments also compare multi-objective algorithms (see [Multiple objectives](multi-objective.md)). Each run then stores its final front and two quality indicators, IGD and hypervolume (explained below), at the end and at every checkpoint. The benchmarks of `ypea.benchmarks.multi_problem` carry their true fronts, so they work as they are. This example compares three algorithms on three problems and prints the mean of each indicator. It takes about a minute:

```python
import ypea
from ypea.benchmarks import multi_problem
from ypea.experiment import Experiment

problems = [
    multi_problem("zdt1"),
    multi_problem("dtlz2", m=3),
    multi_problem("wfg4", m=3),
]
algorithms = {
    "NSGA-II": ypea.NSGAII(),
    "MOEA/D": ypea.MOEAD(),
    "SPEA2": ypea.SPEA2(),
}

exp = Experiment(
    algorithms,
    problems,
    runs=5,
    max_nfe=5_000,
    seed=2026,
    output="results/multi",
)
exp.run()
report = exp.report()

print(report.table(metric="igd", stats=["mean"]))  # lower is better
print(report.table(metric="hypervolume", stats=["mean"]))  # higher is better
report.plot_convergence("zdt1_m2_d30", metric="igd")
```

```text
| Problem | Statistic | NSGA-II | MOEA/D | SPEA2 |
|:---|:---|---:|---:|---:|
| zdt1_m2_d30 | Mean | 1.490e-01 = | **1.109e-01** | 1.553e-01 = |
| dtlz2_m3_d12 | Mean | 3.546e-02 − | **2.676e-02** | 3.907e-02 − |
| wfg4_m3_d24 | Mean | 2.491e-01 − | **1.622e-01** | 2.354e-01 − |
| +/=/− | vs MOEA/D | 0/1/2 | control | 0/1/2 |
| Friedman | Avg. rank | 2.33 | **1.00** | 2.67 |
|  | Holm APV | 0.102 | control | 0.0825 |

Wilcoxon rank sum test against MOEA/D at alpha = 0.05: + better, = no significant difference, − worse.
Friedman test on the mean IGD over 3 problems: chi2 = 4.667, p = 0.097. Iman and Davenport: F = 7, p = 0.0494. Post hoc z test against MOEA/D with Holm adjusted p values (Derrac et al. 2011).
With 3 problems, the p values of the Friedman test are rough: use about 10 problems or more for a ranking.

| Problem | Statistic | NSGA-II | MOEA/D | SPEA2 |
|:---|:---|---:|---:|---:|
| zdt1_m2_d30 | Mean | 6.514e-01 = | **7.434e-01** | 6.357e-01 − |
| dtlz2_m3_d12 | Mean | 7.494e-01 − | **7.702e-01** | 7.445e-01 − |
| wfg4_m3_d24 | Mean | 6.149e-01 − | **6.940e-01** | 6.275e-01 − |
| +/=/− | vs MOEA/D | 0/1/2 | control | 0/0/3 |
| Friedman | Avg. rank | 2.33 | **1.00** | 2.67 |
|  | Holm APV | 0.102 | control | 0.0825 |

Wilcoxon rank sum test against MOEA/D at alpha = 0.05: + better, = no significant difference, − worse.
Friedman test on the mean hypervolume over 3 problems: chi2 = 4.667, p = 0.097. Iman and Davenport: F = 7, p = 0.0494. Post hoc z test against MOEA/D with Holm adjusted p values (Derrac et al. 2011).
With 3 problems, the p values of the Friedman test are rough: use about 10 problems or more for a ranking.
```

The tables have the same statistics and tests as with one objective, and the default `metric="error"` means IGD. `report.values(label, problem, "igd")` gives the final values, and `report.curves` the values at the checkpoints.

Both indicators use only the feasible members of the front, with every objective turned into minimization:

- **IGD** (inverted generational distance) is the average distance from the points of the true front to the nearest point of the found front, so lower is better. It uses the raw objective values, as most papers report it, and the sampled true front in `problem.info["pareto_front"]` (1000 points by default). Objectives with a larger range weigh more: on WFG, whose objectives have the scales 2, 4, 6 and so on, the later objectives dominate.
- **Hypervolume** is the volume of objective space that the found front dominates, up to a reference point, so higher is better. It normalizes each objective by the ideal point z and the nadir point n of the true front, f' = (f - z) / (n - z), and uses the reference point 1.1 in every objective. Values of different problems thus share one scale, with a maximum below 1.1^m. It is exact for up to three objectives and a seeded Monte Carlo estimate above.

For your own problem, give the true front as `info={"pareto_front": F}` (shape (n, m), in the problem's own objective values), or a reference point as `info={"ref_point": r}`. With only a reference point, the report has the hypervolume of the raw values and no IGD. A reference point given with a front replaces the 1.1 point and is normalized like the values. A problem with neither raises an error.

Runs without `max_nfe` have no checkpoints, so no convergence plots. `ypea.tune` accepts only single-objective problems, but `ypea.tuning.sweep` works with several objectives and returns this report.

`examples/experiment_cec2017.py` is a complete script with all of these steps.
