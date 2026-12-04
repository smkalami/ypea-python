variables = {
    ypea.Real("x", lb=-2, ub=5)
    ypea.Real("y", lb=-1, ub=1)
    ypea.Real("z", lb=3, ub=10)
    };

problem = ypea.Problem(vars=variables, objective=@f, sense="max");
result = ypea.DE(max_iter=200, pop_size=20).solve(problem, seed=1);
disp(result.best.obj_value)
disp(result.best.solution)

function value = f(sol)
x = sol.x;
y = sol.y;
z = sol.z;
value = x * y - z^3 - 2 * x - 5 * y + 3 * (x + y) * z^2;
end
