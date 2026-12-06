% daily demand at the four shops: Poisson, with means 4, 6, 8 and 10 units
setup = struct();
setup.warehouse_lead_time = 5;  % days
setup.shop_lead_time = 2;
setup.holding = 1.0;  % per unit and day, at every location
setup.warehouse_order_cost = 100.0;
setup.shop_order_cost = 20.0;
setup.lost_sale_cost = 20.0;
setup.warm_up = 30;  % days before costs count
setup.days = 100;

% common random numbers: 60 demand scenarios, the same for every policy, from the data files
% of the examples
toolbox = fileparts(fileparts(which("ypea.Problem")));  % the folder that holds +ypea and examples
folder = fullfile(toolbox, "examples", "applications", "data");
demand = read_demand(fullfile(folder, "inventory_demand.csv"));

problem = ypea.Problem( ...
    vars={
        ypea.Integer("s", lb=0, ub=[400 80 80 80 80])
        ypea.Integer("q", lb=1, ub=[400 100 100 100 100])
    }, ...
    objective=@(sol) simulate(sol.s, sol.q, demand, setup), ...
    vectorized=true, ...
    name="inventory");
result = ypea.CMAES(pop_size=50, max_nfe=10000).solve(problem, seed=1);
disp(result.summary())

best = result.best.solution;
fprintf("s = %s  Q = %s\n", mat2str(best.s), mat2str(best.q))

% check the policy on 300 new scenarios that the search has never seen
fresh = read_demand(fullfile(folder, "inventory_fresh.csv"));
fprintf("out of sample: %.2f per day\n", simulate(best.s, best.q, fresh, setup))

function cost_per_day = simulate(s, q, demand, setup)
% Mean cost per day of a batch of policies: s and q have one row per policy, warehouse first.
n = size(s, 1);
scenarios = size(demand, 1);
s = reshape(s, n, 1, 5);
big_s = s + reshape(q, n, 1, 5);  % order up to level S

warehouse = repmat(big_s(:, :, 1), 1, scenarios);  % stock on hand: (policy, scenario)
shops = repmat(big_s(:, :, 2:5), 1, scenarios, 1);  % (policy, scenario, shop)
warehouse_pipe = zeros(n, scenarios, setup.warehouse_lead_time);  % stock on the way, one page per day
shop_pipe = zeros(n, scenarios, 4, setup.shop_lead_time);

cost = zeros(n, scenarios, 5);  % by location
for day = 1:setup.warm_up + setup.days
    w = mod(day - 1, setup.warehouse_lead_time) + 1;
    r = mod(day - 1, setup.shop_lead_time) + 1;
    warehouse = warehouse + warehouse_pipe(:, :, w);  % deliveries arrive
    warehouse_pipe(:, :, w) = 0;
    shops = shops + shop_pipe(:, :, :, r);
    shop_pipe(:, :, :, r) = 0;

    today = reshape(demand(:, day, :), 1, scenarios, 4);
    sold = min(shops, today);  % the rest is lost
    lost = today - sold;
    shops = shops - sold;

    position = shops + sum(shop_pipe, 4);
    wanted = (big_s(:, :, 2:5) - position) .* (position <= s(:, :, 2:5));
    share = min(1, warehouse ./ max(sum(wanted, 3), 1));  % rationing
    shipped = floor(wanted .* share);
    warehouse = warehouse - sum(shipped, 3);
    shop_pipe(:, :, :, r) = shipped;

    position = warehouse + sum(warehouse_pipe, 3);
    ordered = (big_s(:, :, 1) - position) .* (position <= s(:, :, 1));
    warehouse_pipe(:, :, w) = ordered;

    if day > setup.warm_up
        cost(:, :, 1) = cost(:, :, 1) + setup.holding * warehouse + setup.warehouse_order_cost * (ordered > 0);
        cost(:, :, 2:5) = cost(:, :, 2:5) + setup.holding * shops + setup.shop_order_cost * (shipped > 0) ...
            + setup.lost_sale_cost * lost;
    end
end
cost_per_day = sum(mean(cost, 2) / setup.days, 3);
end

function demand = read_demand(file)
% One row per scenario and day: scenario, day, then the four shops. Returns (scenario, day, shop).
rows = readmatrix(file, NumHeaderLines=1);
demand = zeros(max(rows(:, 1)), max(rows(:, 2)), 4);
for i = 1:size(rows, 1)
    demand(rows(i, 1), rows(i, 2), :) = rows(i, 3:6);
end
end
