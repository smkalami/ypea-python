# Experiments

Guide: [Experiments and statistics](../guide/experiments.md).

::: ypea.experiment.runner.Experiment
    options:
      members: true

`ypea.experiment.CEC_CHECKPOINTS` holds the CEC reporting points as shares of the budget, for the `checkpoints` setting: 0.01, 0.02, 0.03, 0.05, then 0.1 to 1.0 in steps of 0.1.

::: ypea.experiment.report.Report
    options:
      members: true

::: ypea.experiment.tables.Table
    options:
      members: true

::: ypea.experiment.stats
    options:
      members:
        - rank_sum
        - a12
        - kruskal
        - holm
        - friedman
        - posthoc
