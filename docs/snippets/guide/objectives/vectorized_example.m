v = [9 6 8 7 6 3 6 1 6 6 7 9 9 7 6 9 6 1 2 8];  % values
w = [5 8 2 5 6 1 6 4 1 5 2 2 2 2 2 1 6 3 5 7];  % weights

problem = ypea.Problem( ...
    vars=ypea.Binary("x", shape=20), ...
    objective=@(sol) knapsack_batch(sol, v, w), ...
    sense="max", ...
    outputs=2, ...
    vectorized=true);
result = ypea.DE(max_nfe=10000).solve(problem, seed=1);
disp(result.best.obj_value)

function [value, g] = knapsack_batch(sol, v, w)
x = sol.x;  % n by 20, one solution per row
value = x * v';
g = x * w' - 20;
end
