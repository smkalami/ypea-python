% the two-loop network: node 1 is a reservoir with a fixed head of 210 m
net = struct();
net.demand = [100 100 120 270 330 200] / 3600;  % nodes 2 to 7, m3/s
net.elevation = [150 160 155 150 165 160];  % nodes 2 to 7, m
pipes = [  % from node, to node
    1 2
    2 3
    2 4
    4 5
    4 6
    6 7
    3 5
    5 7
    ];
net.length = 1000 * ones(1, 8);  % m
net.reservoir_head = 210;  % m
inches = [1 2 3 4 6 8 10 12 14 16 18 20 22 24];
net.diameters = inches * 0.0254;  % m
net.unit_cost = [2 5 8 11 16 23 32 50 60 90 130 170 300 550];  % $ per m

% incidence of the pipes and nodes 2 to 7: -1 where a pipe starts, +1 where it ends
net.A = zeros(8, 6);
net.fixed = zeros(1, 8);  % the reservoir head, for pipes that start at node 1
for k = 1:8
    start_node = pipes(k, 1);
    end_node = pipes(k, 2);
    if start_node == 1
        net.fixed(k) = -net.reservoir_head;
    else
        net.A(k, start_node - 1) = -1;
    end
    net.A(k, end_node - 1) = 1;
end

problem = ypea.Problem( ...
    vars=ypea.Integer("d", shape=8, lb=1, ub=14), ...  % a position in the catalog for each pipe
    objective=@(sol) network_cost(sol, net), ...
    outputs=2, ...
    vectorized=true, ...
    name="two-loop", ...
    optimum=419000);
result = ypea.DE(max_nfe=20000).solve(problem, seed=1);
disp(result.summary())

best = result.best.solution.d;
fprintf("diameters (inches): %s\n", mat2str(inches(best)))
fprintf("pressure heads (m): %s\n", mat2str(round(heads(net.diameters(best), net) - net.elevation, 2)))

function [cost, shortfall] = network_cost(sol, net)
choice = sol.d;  % (n, 8): the catalog position of each pipe in a batch of designs
n = size(choice, 1);
cost = sum(net.unit_cost(choice) .* net.length, 2);
shortfall = zeros(n, 6);
for i = 1:n
    pressure = heads(net.diameters(choice(i, :)), net) - net.elevation;
    shortfall(i, :) = 30 - pressure;  % at least 30 m of pressure head at every node
end
end

function h = heads(d, net)
% Head at nodes 2 to 7 for one design (a row of diameters in m).
%
% Global gradient algorithm: Newton's method on the Hazen-Williams head loss of every
% pipe and the flow balance of every node.
A = net.A;
r = 10.667 * net.length ./ (130^1.852 * d.^4.871);  % pipe resistance
q = pi / 4 * d.^2;  % start with a velocity of 1 m/s
h = net.reservoir_head * ones(1, 6);
for iteration = 1:50
    abs_q = max(abs(q), 1e-8);
    slope = 1.852 * r .* abs_q.^0.852;
    pipe_error = r .* abs_q.^0.852 .* q + h * A' + net.fixed;  % head loss - head drop
    node_error = q * A - net.demand;  % inflow - outflow - demand
    matrix = A' * diag(1 ./ slope) * A;
    rhs = node_error - (pipe_error ./ slope) * A;
    dh = (matrix \ rhs')';
    dq = -(pipe_error + dh * A') ./ slope;
    h = h + dh;
    q = q + dq;
    if max(abs(dq)) < 1e-9
        break
    end
end
end
