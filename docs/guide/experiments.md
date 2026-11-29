# Experiments and statistics

An experiment runs several algorithms on several problems, many times each, and compares them with tables, statistical tests and figures. `ypea.Experiment` runs and stores the runs, and `ypea.Report` analyzes them.

Statistical tests need SciPy (`pip install "ypea[stats]"`) and figures need matplotlib (`pip install "ypea[plot]"`). Without them, the tables still have the statistics and the Friedman ranks.

## Running an experiment

```python
import ypea
from ypea.experiment import Experiment

problems = ypea.benchmarks.cec2017(10, functions=[1, 5, 11])
algorithms = {"DE": ypea.DE(), "PSO": ypea.PSO(), "L-SHADE": ypea.LSHADE()}

exp = Experiment(algorithms, problems, runs=5, max_nfe=3_000, seed=2026, output="results/cec2017")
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

The output folder holds `metadata.json` and one file per run, `runs/<label>/<problem>/run_<i>.json`. `run()` skips every run already stored with the same settings, problem, budget and seeds. So an interrupted experiment continues where it stopped, added runs or problems run alone, and a run whose settings changed runs again:

```python
exp = Experiment(algorithms, problems, runs=6, max_nfe=3_000, seed=2026, output="results/cec2017")
exp.run()  # only run 5 of each pair is new
```

## Reports

`exp.report()` reads the runs, and `Report.load(folder)` does the same later from the output folder:

```python
report = ypea.Report.load("results/cec2017")
report.zero_below = 1e-8  # the CEC rule: errors below 1e-8 count as 0
table = report.table(stat="mean", baseline="L-SHADE")
print(table)
```

For every problem, the table has the mean, standard deviation, best, worst and median of the final error, with the best of each row in bold:

| Problem | Statistic | DE | PSO | L-SHADE |
|:---|:---|---:|---:|---:|
| cec2017_f1_d10 | Mean | 7.041e+08 − | 2.353e+07 − | **1.474e+07** |
|  | Std | 1.492e+08 | 6.358e+06 | 5.502e+06 |
|  | Best | 5.494e+08 | 1.513e+07 | **6.283e+06** |
|  | Worst | 9.195e+08 | 3.380e+07 | **2.125e+07** |
|  | Median | 6.730e+08 | 2.310e+07 | **1.481e+07** |
| cec2017_f5_d10 | Mean | 6.021e+01 − | 4.190e+01 − | **2.778e+01** |
|  | ... | | | |
| cec2017_f11_d10 | Mean | 1.149e+02 − | 7.221e+01 = | **3.100e+01** |
|  | ... | | | |
| +/=/− | vs L-SHADE | 0/0/3 | 0/1/2 | control |
| Friedman | Avg. rank | 3.00 | 2.00 | **1.00** |
|  | Holm APV | 0.0286 | 0.221 | control |

Notes below the table name the tests and give the Friedman statistic and its p value. This tiny example only shows the format: a real study needs more runs and the full budget.

The `metric` is the error `abs(f - optimum)` by default (`metric="error"`), or the objective value on problems without a known optimum. `metric="obj_value"` always uses the objective value.

### Statistical tests

The tests follow Derrac, Garcia, Molina and Herrera (2011):

- **Wilcoxon rank sum test** of each algorithm against the control on each problem, at `alpha=0.05`. `+` means significantly better than the control, `=` no significant difference, `−` significantly worse, and the `+/=/−` row counts them. The control is `baseline`, or else the algorithm with the best Friedman rank. `test=None` turns the test off.
- **Friedman test** over the problems on the chosen statistic (`stat`, the mean by default): the average rank of each algorithm (lower is better), and the Friedman and Iman and Davenport statistics with their p values.
- **Post hoc test**: each algorithm against the control, with Holm adjusted p values (APV).

`table.data` holds the numbers, for example `table.data["friedman"]["ranks"]`. `report.values(label, problem)` gives the final values of the runs, and `report.curves(label, problem)` the best value of every run along the evaluations.

### Exporting tables

```python
table.to_csv("results/cec2017/table.csv")
table.to_markdown("results/cec2017/table.md")
table.to_latex("results/cec2017/table.tex", caption="Mean error on CEC 2017, D = 10", label="tab:cec")
table.to_html("results/cec2017/table.html")
```

Each method also returns the text. The LaTeX table needs `\usepackage{booktabs}`, and `to_dataframe()` gives a pandas DataFrame if pandas is installed.

### Figures and the HTML report

```python
import matplotlib.pyplot as plt

ax = report.plot_convergence("cec2017_f5_d10")  # median and 25 to 75 percent band
ax.figure.savefig("results/cec2017/convergence_f5.pdf")
plt.close(ax.figure)

ax = report.plot_box("cec2017_f5_d10")  # final errors
ax = report.plot_ranks()  # Friedman ranks
plt.close("all")

path = report.save_html()  # results/cec2017/report.html
```

The figures fit one column of a paper (3.5 by 2.6 inches, 8 point text). `save_html` writes one self-contained page with the settings, the table and every figure.

<figure markdown="span">
  ![Convergence band, box plot and rank bars of a small experiment](../assets/figures/experiment.svg)
  <figcaption>The three report figures for a small experiment (DE, PSO and CMA-ES with default settings, shifted Rastrigin and Rosenbrock in 10 dimensions, 10 runs of 10 000 evaluations): <code>plot_convergence</code>, <code>plot_box</code> and <code>plot_ranks</code>.</figcaption>
</figure>

## Parameter sweeps

`Experiment.sweep` runs one algorithm with every combination of the given values:

```python
sweep = Experiment.sweep(ypea.DE, {"crossover_prob": [0.1, 0.9], "beta_max": [0.7, 0.9]},
                         problems[:2], runs=3, max_nfe=2_000)
print(list(sweep.algorithms))
```

```text
['DE(crossover_prob=0.1, beta_max=0.7)', 'DE(crossover_prob=0.1, beta_max=0.9)', 'DE(crossover_prob=0.9, beta_max=0.7)', 'DE(crossover_prob=0.9, beta_max=0.9)']
```

For automatic tuning with racing, see [Tuning](../tuning.md).

## Several objectives

Experiments also compare multi-objective algorithms. Each run then stores its final front and the IGD and hypervolume at the end and at every checkpoint. The benchmarks of `ypea.benchmarks.multi_problem` carry their true fronts, so they work as they are:

```python
from ypea.benchmarks import multi_problem

problems = [multi_problem("zdt1"), multi_problem("dtlz2", m=3), multi_problem("wfg4", m=3)]
algorithms = {"NSGA-II": ypea.NSGAII(), "MOEA/D": ypea.MOEAD(), "SPEA2": ypea.SPEA2()}
exp = Experiment(algorithms, problems, runs=5, max_nfe=5_000, seed=2026, output="results/multi")
report = exp.run().report()

report.table(metric="igd")           # lower is better
report.table(metric="hypervolume")   # higher is better
report.plot_convergence("zdt1_m2_d30", metric="igd")
```

The tables have the same statistics and tests as with one objective, and the default `metric="error"` means IGD. `report.values(label, problem, "igd")` gives the final values, and `report.curves` the values at the checkpoints.

Both indicators use only the feasible members of the front, with every objective turned into minimization:

- **IGD** uses the raw objective values, as most papers report it, and the sampled true front in `problem.info["pareto_front"]` (1000 points by default). Objectives with a larger range weigh more: on WFG, whose objectives have the scales 2, 4, 6 and so on, the later objectives dominate.
- **Hypervolume** normalizes each objective by the ideal point z and the nadir point n of the true front, f' = (f - z) / (n - z), and uses the reference point 1.1 in every objective. Values of different problems thus share one scale, with a maximum below 1.1^m. It is exact for up to three objectives and a seeded Monte Carlo estimate above.

For your own problem, give the true front as `info={"pareto_front": F}` (shape (n, m), in the problem's own objective values), or a reference point as `info={"ref_point": r}`. With only a reference point, the report has the hypervolume of the raw values and no IGD. A reference point given with a front replaces the 1.1 point and is normalized like the values. A problem with neither raises an error.

Runs without `max_nfe` have no checkpoints, so no convergence plots. `ypea.tune` accepts only single-objective problems, but `ypea.tuning.sweep` works with several objectives and returns this report.

`examples/experiment_cec2017.py` is a complete script with all of these steps.
