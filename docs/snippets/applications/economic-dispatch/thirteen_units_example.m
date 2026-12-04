demand = 1800;  % MW

% fuel cost of each unit: a + b P + c P^2 + |e sin(f (P_min - P))| in $/h
a = [550 309 307 240 240 240 240 240 240 126 126 126 126];
b = [8.10 8.10 8.10 7.74 7.74 7.74 7.74 7.74 7.74 8.60 8.60 8.60 8.60];
c = [0.00028 0.00056 0.00056 0.00324 0.00324 0.00324 0.00324 0.00324 0.00324 ...
    0.00284 0.00284 0.00284 0.00284];
e = [300 200 200 150 150 150 150 150 150 100 100 100 100];
f = [0.035 0.042 0.042 0.063 0.063 0.063 0.063 0.063 0.063 0.084 0.084 0.084 0.084];
p_min = [0 0 0 60 60 60 60 60 60 40 40 55 55];
p_max = [680 360 360 180 180 180 180 180 180 120 120 120 120];

objective = @(sol) dispatch(sol.power, a, b, c, e, f, p_min, p_max, demand);
problem = ypea.Problem( ...
    vars=ypea.Real("power", lb=p_min(1:12), ub=p_max(1:12)), ...
    objective=objective, ...
    outputs=2, ...
    name="13 units");
result = ypea.DE(max_nfe=100000).solve(problem, seed=1);
disp(result.summary())

function [cost, out_of_range] = dispatch(power, a, b, c, e, f, p_min, p_max, demand)
% the optimizer sets units 1 to 12, and unit 13 takes the rest of the demand
last = demand - sum(power);
power = [power, last];
cost = sum(a + b .* power + c .* power.^2 + abs(e .* sin(f .* (p_min - power))));
out_of_range = max(p_min(13) - last, last - p_max(13));  % <= 0 when unit 13 is within its limits
end
