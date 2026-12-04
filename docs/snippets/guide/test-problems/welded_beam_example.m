problem = ypea.problems.welded_beam();
result = ypea.LSHADE(max_nfe=20000).solve(problem, seed=1);
fprintf("%.16g %d %.16g\n", result.best.obj_value, result.best.feasible, problem.optimum);
