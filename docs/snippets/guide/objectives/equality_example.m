variables = {
    ypea.Real("x", lb=-2, ub=2)
    ypea.Real("y", lb=-2, ub=2)
    };
problem = ypea.Problem(vars=variables, objective=@circle);
result = ypea.LSHADE(max_nfe=50000).solve(problem, seed=0);
fprintf("%.15g %d\n", result.best.obj_value, result.best.feasible);

function [f, g, h] = circle(sol)
f = sol.x + sol.y;
g = [];
h = sol.x^2 + sol.y^2 - 1;  % stay on the unit circle
end
