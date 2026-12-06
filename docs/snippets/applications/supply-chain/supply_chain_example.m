n_sites = 12;

% the instance, from the data files of the examples
toolbox = fileparts(fileparts(which("ypea.Problem")));  % the folder that holds +ypea and examples
folder = fullfile(toolbox, "examples", "applications", "data");
site_table = readmatrix(fullfile(folder, "supply_chain_sites.csv"), NumHeaderLines=1);  % x, y, green
customer_table = readmatrix(fullfile(folder, "supply_chain_customers.csv"), NumHeaderLines=1);  % x, y, demand
sites = site_table(:, 1:2);  % positions in km
customers = customer_table(:, 1:2);
green = site_table(:, 3)' == 1;  % sites with green energy
chain = struct();
chain.demand = customer_table(:, 3);  % units per day
chain.distance = sqrt((customers(:, 1) - sites(:, 1)').^2 + (customers(:, 2) - sites(:, 2)').^2);

% by size: 0 closed, 1 small, 2 large (positions 1, 2 and 3)
chain.opening_cost = [0 500 900];  % per day
chain.capacity = [0 400 1000];  % units per day
chain.premium = ones(1, n_sites);
chain.premium(green) = 1.5;  % green sites cost 50 percent more to open
chain.handling_co2 = 0.4 * ones(1, n_sites);  % kg of CO2 per unit handled
chain.handling_co2(green) = 0.05;
chain.transport_cost = 0.1;  % per unit and km
chain.transport_co2 = 0.002;  % kg per unit and km

problem = ypea.Problem( ...
    vars=ypea.Integer("size", shape=n_sites, lb=0, ub=2), ...
    objective=@(sol) cost_and_co2(sol, chain), ...
    outputs=2, ...
    n_obj=2, ...
    vectorized=true, ...
    name="supply chain");
result = ypea.NSGAIII(max_nfe=20000, space="native").solve(problem, seed=1);
disp(result.summary())

function [f, excess] = cost_and_co2(sol, chain)
site_size = sol.size;  % (n, 12): the size of each site in a batch of designs
[n, n_sites] = size(site_size);
cost = zeros(n, 1);
co2 = zeros(n, 1);
excess = zeros(n, 1);
for i = 1:n
    open_sites = find(site_size(i, :) > 0);
    if isempty(open_sites)  % every site closed: serves nobody
        cost(i) = Inf;
        co2(i) = Inf;
        excess(i) = Inf;
        continue
    end
    % each customer goes to its nearest open site
    [km, nearest] = min(chain.distance(:, open_sites), [], 2);
    load = zeros(1, n_sites);
    for c = 1:numel(nearest)
        site = open_sites(nearest(c));
        load(site) = load(site) + chain.demand(c);
    end

    level = site_size(i, :) + 1;  % the position of each size in the tables
    transport = sum(km .* chain.demand);  % unit km
    cost(i) = sum(chain.opening_cost(level) .* chain.premium) + chain.transport_cost * transport;
    co2(i) = chain.transport_co2 * transport + sum(load .* chain.handling_co2);
    excess(i) = max(load - chain.capacity(level));  % <= 0 when every site has room
end
f = [cost, co2];
end
