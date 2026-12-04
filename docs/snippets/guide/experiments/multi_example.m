problems = {
    ypea.benchmarks.multi_problem("zdt1")
    ypea.benchmarks.multi_problem("dtlz2", m=3)
    ypea.benchmarks.multi_problem("wfg4", m=3)
    };
algorithms = {
    ypea.NSGAII()
    ypea.MOEAD()
    ypea.SPEA2()
    };
labels = ["NSGA-II", "MOEA/D", "SPEA2"];

exp = ypea.experiment.Experiment( ...
    algorithms, ...
    problems, ...
    labels=labels, ...
    runs=5, ...
    max_nfe=5000, ...
    seed=2026, ...
    output="results/multi");
exp.run();
report = exp.report();

disp(report.table(metric="igd", stats="mean"))  % lower is better
disp(report.table(metric="hypervolume", stats="mean"))  % higher is better
report.plot_convergence("zdt1_m2_d30", metric="igd");
