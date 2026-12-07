problem = ypea.problems.random_tsp(50, seed=2);

moves = struct("Permutation", "inversion");
two_opt = ypea.HillClimbing(moves=moves, restart=false);

alg = ypea.GA(space="encoded", local_search=two_opt, local_search_nfe=500, max_nfe=50000);
result = alg.solve(problem, seed=1);
disp(result.summary())
