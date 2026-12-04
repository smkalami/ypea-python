problem = ypea.Problem(vars=ypea.Real("x", shape=2, lb=-2, ub=2), objective=@circle);
result = ypea.LSHADE(max_nfe=5000).solve(problem, seed=1);
disp(round(result.best.solution.x, 4))
disp(result.best.feasible)

function [f, g] = circle(sol)
x = sol.x(1);
y = sol.x(2);
f = (x - 2)^2 + (y - 1)^2;
g = x^2 + y^2 - 1;  % stay inside the unit circle
end
