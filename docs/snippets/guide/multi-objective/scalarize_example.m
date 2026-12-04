problem = ypea.Problem(vars=ypea.Real("x", shape=5, lb=0, ub=1), objective=@zdt1_like, n_obj=2);
single = ypea.scalarize(problem, [0.5 0.5]);                           % weighted sum
tcheb = ypea.scalarize(problem, [0.5 0.5], "tchebycheff", ideal=[0 0]);  % Tchebycheff
result = ypea.LSHADE(max_nfe=5000).solve(tcheb, seed=1);

best = result.best.solution;
values = zdt1_like(best);  % both objectives of the best solution
disp(round(best.x, 3))
disp(round(values, 3))

function f = zdt1_like(sol)
x = sol.x;
g = 1 + 9 * mean(x(2:end));
f = [x(1), g * (1 - sqrt(x(1) / g))];
end
