variables = {
    ypea.Real("x", lb=-2, ub=2)
    ypea.Real("y", lb=-2, ub=2)
    };
problem = ypea.Problem(vars=variables, objective=@circle);
result = ypea.LSHADE(max_nfe=5000).solve(problem, seed=1);
best = result.best.solution;
disp([round(best.x, 4), round(best.y, 4)])
disp(result.best.feasible)

function [f, g] = circle(sol)
f = (sol.x - 2)^2 + (sol.y - 1)^2;
g = sol.x^2 + sol.y^2 - 1;  % stay inside the unit circle
end
