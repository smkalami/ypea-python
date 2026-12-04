problem = ypea.problems.circle_tsp(20, seed=1);  % 20 cities on a circle
result = ypea.GA(max_nfe=20000, space="native").solve(problem, seed=1);
disp([result.best.obj_value, problem.optimum])
disp(result.best.solution.tour)
