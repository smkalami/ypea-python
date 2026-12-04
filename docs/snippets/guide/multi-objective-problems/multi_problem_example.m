problem = ypea.benchmarks.multi_problem("dtlz2", m=3);
fprintf("%s %d %s\n", problem.name, problem.n_obj, mat2str(size(problem.info.pareto_front)));
