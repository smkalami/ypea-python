problem = ypea.problems.random_tsp(50, seed=2);

alg = ypea.HillClimbing(max_nfe=50000);
result = alg.solve(problem, seed=1);
disp(result.summary())
