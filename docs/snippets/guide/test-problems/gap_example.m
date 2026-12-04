problem = ypea.problems.orlib_gap(1);
ga = ypea.GA(max_nfe=20000, mutation_prob=0.5, space="native");
result = ga.solve(problem, seed=1);
fprintf("%s %g %d %g\n", problem.name, result.best.obj_value, result.best.feasible, problem.optimum);
