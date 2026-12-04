front = ypea.benchmarks.pareto_front("dtlz2", 1000, 3);
points = 1.05 * ypea.benchmarks.pareto_front("dtlz2", 28, 3);

igd = ypea.indicators.igd(points, front);
gd = ypea.indicators.gd(points, front);
hv = ypea.indicators.hypervolume(points, [1.1 1.1 1.1]);
spacing = ypea.indicators.spacing(points);
fprintf("%.4f %.4f\n", igd, gd);
fprintf("%.4f %.4f\n", hv, spacing);
