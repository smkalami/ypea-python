demand = 1263;  % MW

% fuel cost of each unit: a + b P + c P^2 in $/h, with its output P in MW
a = [240 200 220 200 220 190];
b = [7.0 10.0 8.5 11.0 10.5 12.0];
c = [0.0070 0.0095 0.0090 0.0090 0.0080 0.0075];

% output limits for this hour, after the ramp rate limits
lower = [320 80 100 60 100 50];
upper = [500 200 265 150 200 120];

% prohibited operating zones: two ranges per unit where it must not run
zones = {
    [210 240; 350 380]
    [90 110; 140 160]
    [150 170; 210 240]
    [80 90; 110 120]
    [90 110; 140 150]
    [75 85; 100 105]
    };

% transmission loss coefficients (Kron's formula), per unit on a 100 MVA base
B = [
    0.0017 0.0012 0.0007 -0.0001 -0.0005 -0.0002
    0.0012 0.0014 0.0009 0.0001 -0.0006 -0.0001
    0.0007 0.0009 0.0031 0.0000 -0.0010 -0.0006
    -0.0001 0.0001 0.0000 0.0024 -0.0006 -0.0008
    -0.0005 -0.0006 -0.0010 -0.0006 0.0129 -0.0002
    -0.0002 -0.0001 -0.0006 -0.0008 -0.0002 0.0150
    ];
B0 = 1e-3 * [-0.3908 -0.1297 0.7047 0.0591 0.2161 -0.6635];
B00 = 0.0056;

objective = @(sol) dispatch(sol.power, a, b, c, zones, B, B0, B00, demand);
problem = ypea.Problem( ...
    vars=ypea.Real("power", lb=lower, ub=upper), ...
    objective=objective, ...
    outputs=3, ...
    name="6 units");
result = ypea.LSHADE(max_nfe=30000).solve(problem, seed=1);
disp(result.summary())
disp(round(result.best.solution.power, 2))

function [cost, inside, balance] = dispatch(power, a, b, c, zones, B, B0, B00, demand)
cost = sum(a + b .* power + c .* power.^2);

% inequalities (<= 0): how far a unit runs inside a prohibited zone
inside = zeros(1, 12);
for unit = 1:6
    for k = 1:2
        low = zones{unit}(k, 1);
        high = zones{unit}(k, 2);
        inside(2 * (unit - 1) + k) = min(power(unit) - low, high - power(unit));
    end
end

% equality (= 0): generation covers the demand and the losses
p = power / 100;  % per unit
losses = 100 * (p * B * p' + B0 * p' + B00);
balance = sum(power) - demand - losses;
end
