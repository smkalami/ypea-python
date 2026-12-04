problem = ypea.Problem(vars=ypea.Real("x", shape=10, lb=-5.12, ub=5.12), objective=@rastrigin);

de = ypea.DE(max_nfe=30000, pop_size=50, crossover_prob=0.2);  % 0.2 suits separable functions such as Rastrigin

result = de.solve(problem, seed=1);
disp(result.summary())
disp(round(result.best.solution.x, 3))

function value = rastrigin(sol)
x = sol.x;
value = 10 * numel(x) + sum(x.^2 - 10 * cos(2 * pi * x));
end
