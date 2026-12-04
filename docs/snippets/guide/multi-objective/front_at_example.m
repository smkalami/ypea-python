problem = ypea.Problem(vars=ypea.Real("x", shape=5, lb=0, ub=1), objective=@zdt1_like, n_obj=2);
result = ypea.RandomSearch(max_nfe=5000).solve(problem, seed=1);
checkpoints = [100, 1000, 5000];
for nfe = checkpoints
    front = result.history.front_at(nfe);
    fprintf("%d %d %s\n", nfe, size(front, 1), mat2str(round(min(front, [], 1), 3)));
end

function f = zdt1_like(sol)
x = sol.x;
g = 1 + 9 * mean(x(2:end));
f = [x(1), g * (1 - sqrt(x(1) / g))];
end
