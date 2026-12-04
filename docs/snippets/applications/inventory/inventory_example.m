mean_demand = [4 6 8 10];  % units per day at each shop
setup = struct();
setup.warehouse_lead_time = 5;  % days
setup.shop_lead_time = 2;
setup.holding = 1.0;  % per unit and day, at every location
setup.warehouse_order_cost = 100.0;
setup.shop_order_cost = 20.0;
setup.lost_sale_cost = 20.0;
setup.warm_up = 30;  % days before costs count
setup.days = 100;
n_days = setup.warm_up + setup.days;

% common random numbers: 60 demand scenarios, the same for every policy
demand = poisson_draws(ypea.Rng(2026), mean_demand, 60, n_days);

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
fresh = poisson_draws(ypea.Rng(99), mean_demand, 300, n_days);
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

function counts = poisson_draws(generator, mean_demand, n_scenarios, n_days)
% Poisson demands, (scenario, day, shop). Core MATLAB has no Poisson generator, so this
% multiplies uniform numbers until the product drops below exp(-mean) (Knuth's method).
limit = repmat(reshape(exp(-mean_demand), 1, 1, []), n_scenarios, n_days, 1);
counts = zeros(size(limit));
product = generator.random(size(limit));
active = product > limit;
while any(active(:))
    counts(active) = counts(active) + 1;
    product(active) = product(active) .* generator.random(nnz(active), 1);
    active = product > limit;
end
end
