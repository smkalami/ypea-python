problem = ypea.problems.nqueens(12);
sa = ypea.SA(max_nfe=20000, initial_temp=1, final_temp=0.01, space="native");
result = sa.solve(problem, seed=1);
disp(result.best.obj_value)
disp(result.best.solution.q)
