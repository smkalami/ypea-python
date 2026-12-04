problems = ypea.benchmarks.cec2017(10, functions=[1 5 11]);
algorithms = {
    ypea.DE()
    ypea.PSO()
    ypea.LSHADE()
    };
labels = ["DE", "PSO", "L-SHADE"];

exp = ypea.experiment.Experiment( ...
    algorithms, ...
    problems, ...
    labels=labels, ...
    runs=5, ...
    max_nfe=3000, ...
    seed=2026, ...
    output="results/cec2017");
exp.run();
report = exp.report();

ax = report.plot_convergence("cec2017_f5_d10");  % median and 25 to 75 percent band
exportgraphics(ax.Parent, "results/cec2017/convergence_f5.pdf");
close(ax.Parent);

ax = report.plot_box("cec2017_f5_d10");  % final errors
ax = report.plot_ranks();  % Friedman ranks
close all

path = report.save_html();  % results/cec2017/report.html
