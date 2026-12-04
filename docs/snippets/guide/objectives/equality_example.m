problem = ypea.Problem(vars=ypea.Real("x", shape=2, lb=-2, ub=2), objective=@circle);
result = ypea.LSHADE(max_nfe=50000).solve(problem, seed=0);
fprintf("%.15g %d\n", result.best.obj_value, result.best.feasible);

function [f, g, h] = circle(sol)
% minimize x + y on the unit circle
x = sol.x(1);
y = sol.x(2);
f = x + y;
g = [];
h = x^2 + y^2 - 1;
end
