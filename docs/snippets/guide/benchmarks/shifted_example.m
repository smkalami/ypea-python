problem = ypea.benchmarks.problem("rastrigin", 10, shift=true, rotate=true, seed=3);
disp(problem.name)
optimum = struct("x", problem.info.x_opt);  % the moved optimum
disp(problem.objective(optimum))
