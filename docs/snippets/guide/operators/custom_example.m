problem = ypea.problems.random_tsp(40, seed=3);

sa = ypea.SA( ...
    max_nfe=20000, ...
    initial_temp=50, ...
    final_temp=0.1, ...
    space="native", ...
    operators=struct("tour", {{[], @reverse_segment}}));
result = sa.solve(problem, seed=1);
fprintf("%.2f\n", result.best.obj_value);

function y = reverse_segment(x, rng)
% Reverse a random segment of each tour in the batch x (one tour per row).
y = x;
n = size(y, 2);
for r = 1:size(y, 1)
    ends = sort(rng.index(n, 1, 2));
    i = ends(1);
    j = ends(2);
    y(r, i:j) = y(r, j:-1:i);
end
end
