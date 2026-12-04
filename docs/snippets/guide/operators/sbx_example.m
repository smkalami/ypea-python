sphere = ypea.benchmarks.problem("sphere", 10);
crossover = ypea.operators.SBX(eta=15);
mutation = ypea.operators.PolynomialMutation(eta=20);

ga = ypea.GA(max_nfe=20000, crossover=crossover, mutation=mutation);
result = ga.solve(sphere, seed=1);
fprintf("%.3g\n", result.best.obj_value);
