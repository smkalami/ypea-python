problem = ypea.Problem( ...
    vars=ypea.Real("x", shape=10, lb=-5, ub=5), ...
    objective=@(sol) sum(sol.x.^2), ...
    name="sphere");

[result, values] = solve_and_record(problem);
fprintf("%d %d\n", numel(values), values(end) == result.best.obj_value);

function [result, values] = solve_and_record(problem)
values = [];
result = ypea.DE(max_iter=50).solve(problem, seed=1, callbacks={@record});

    function record(alg)
        values(end + 1) = alg.best.F(1);
    end
end
