variables = {
    ypea.Real("x", lb=-5, ub=5)
    ypea.Real("y", lb=-5, ub=5)
    };
problem = ypea.Problem(vars=variables, vectorized=true);
run = ypea.DE(max_nfe=1000, pop_size=20).ask_tell(problem, seed=1);
while ~run.done
    batch = run.ask();
    [f, g] = design(batch);
    run.tell(f, g);  % arrays for the whole batch
end
result = run.result();
disp(round(result.best.obj_value, 3))

function [f, g] = design(sol)
% minimize (x - 2)^2 + (y - 1)^2 subject to x + y <= 2
f = (sol.x - 2).^2 + (sol.y - 1).^2;
g = sol.x + sol.y - 2;
end
