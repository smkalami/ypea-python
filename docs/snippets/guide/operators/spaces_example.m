problem = ypea.problems.random_tsp(40, seed=3);

spaces = ["encoded", "native"];
for space = spaces
    ga = ypea.GA(max_nfe=20000, mutation_prob=0.5, space=space);
    result = ga.solve(problem, seed=1);
    fprintf("%-8s %.2f\n", space, result.best.obj_value);
end
