[mean_return, cov_matrix, frontier] = ypea.problems.port1();  % 31 assets of the Hang Seng index
n_assets = 10;  % assets in the portfolio
min_share = 0.01;  % smallest share of the budget for a held asset

problem = ypea.Problem( ...
    vars={
        ypea.Selection("assets", n=numel(mean_return), k=n_assets)
        ypea.Real("share", shape=n_assets, lb=0, ub=1)
    }, ...
    objective=@(sol) risk_and_return(sol, mean_return, cov_matrix, n_assets, min_share), ...
    n_obj=2, ...
    vectorized=true, ...
    name="port1");
result = ypea.NSGAII(max_nfe=100000).solve(problem, seed=1);
disp(result.summary())

function f = risk_and_return(sol, mean_return, cov_matrix, n_assets, min_share)
held = sol.assets;  % (n, 10): which assets each portfolio holds
share = sol.share;  % (n, 10): free shares in [0, 1]

% weights that sum to 1, each at least min_share
all_zero = sum(share, 2) == 0;
share(all_zero, :) = 1;  % all zero: equal shares
total = sum(share, 2);
w = min_share + (1 - n_assets * min_share) * share ./ total;

expected = sum(w .* mean_return(held), 2);
n = size(held, 1);
variance = zeros(n, 1);
for i = 1:n
    variance(i) = w(i, :) * cov_matrix(held(i, :), held(i, :)) * w(i, :)';
end
f = [variance, -expected];  % minimize the risk, maximize the return
end
