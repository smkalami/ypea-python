problem = ypea.benchmarks.multi_problem("zdt1");
result = ypea.NSGAII(max_nfe=20000).solve(problem, seed=1);
ax = ypea.plot.front(result.front.obj_values, true_front=problem.info.pareto_front);
exportgraphics(ax.Parent, fullfile(tempdir, "front.png"));
