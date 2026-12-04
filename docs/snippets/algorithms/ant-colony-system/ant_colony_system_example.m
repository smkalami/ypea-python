problem = ypea.problems.random_tsp(50, seed=2);
distances = problem.info.distances;
n = size(distances, 1);
heuristic = struct("tour", 1 ./ (distances + eye(n)));  % the diagonal is never used

alg = ypea.AntColonySystem(heuristic=heuristic, max_nfe=50000);
result = alg.solve(problem, seed=1);
disp(result.summary())
