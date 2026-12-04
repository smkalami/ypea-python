problem = ypea.Problem( ...
    vars=ypea.Real("x", shape=10, lb=-5, ub=5), ...
    objective=@(sol) sum(sol.x.^2), ...
    name="sphere");

result = ypea.DE(max_iter=1000).solve(problem, seed=1, callbacks={@good_enough});
fprintf("%s %d\n", result.stop_reason, result.iterations);

function stop = good_enough(alg)
stop = alg.best.F(1) < 1e-3;
end
