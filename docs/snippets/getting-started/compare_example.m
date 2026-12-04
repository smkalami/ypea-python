problem = ypea.Problem(vars=ypea.Real("x", shape=10, lb=-5.12, ub=5.12), objective=@rastrigin);

algorithms = {
    ypea.PSO(max_nfe=10000)
    ypea.GA(max_nfe=10000)
    ypea.LSHADE(max_nfe=10000)
    ypea.IPOPCMAES(max_nfe=10000)
    };

for k = 1:numel(algorithms)
    alg = algorithms{k};
    result = alg.solve(problem, seed=1);
    fprintf("%-12s %10.4g\n", alg.short_name, result.best.obj_value);
end

function value = rastrigin(sol)
x = sol.x;
value = 10 * numel(x) + sum(x.^2 - 10 * cos(2 * pi * x));
end
