v = [9 6 8 7 6 3 6 1 6 6 7 9 9 7 6 9 6 1 2 8];  % values
w = [5 8 2 5 6 1 6 4 1 5 2 2 2 2 2 1 6 3 5 7];  % weights

problem = ypea.Problem( ...
    vars=ypea.Binary("x", shape=20), ...
    objective=@(sol) knapsack(sol, v, w), ...
    sense="max", ...
    outputs=2);
pool = parpool(2);  % or leave it out, and parfor starts the default pool
result = ypea.DE(max_nfe=10000).solve(problem, seed=1, parallel=true);
disp(result.best.obj_value)
delete(pool)

function [value, g] = knapsack(sol, v, w)
value = v * sol.x(:);       % total value
g = w * sol.x(:) - 20;      % total weight at most 20
end
