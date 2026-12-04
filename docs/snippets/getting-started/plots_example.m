problem = ypea.problems.circle_tsp(20, seed=1);
result = ypea.GA(max_nfe=20000, space="native").solve(problem, seed=1);

ax = ypea.plot.convergence(result);
exportgraphics(ax.Parent, fullfile(tempdir, "convergence.png"));

ax = ypea.problems.plot_tour(problem, result);
exportgraphics(ax.Parent, fullfile(tempdir, "tour.png"));
