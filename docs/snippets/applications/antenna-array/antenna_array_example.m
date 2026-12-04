half = 50;  % elements on each side of the center
u = linspace(0, 1, 2001);  % u = sin(angle from broadside), one half of the symmetric pattern
% pair n (n = 1 at the center) adds 2 cos(pi (n - 0.5) u) to the pattern
pair_pattern = 2 * cos(pi * u' * ((1:half) - 0.5));  % one row per angle, one column per pair

problem = ypea.Problem( ...
    vars=ypea.Binary("on", shape=half - 1), ...
    objective=@(sol) peak_side_lobe(sol, pair_pattern), ...
    vectorized=true, ...
    name="thinned array");
result = ypea.ILS(max_nfe=50000).solve(problem, seed=1);
disp(result.summary())
fprintf("elements on: %d of %d\n", 2 * (sum(result.best.solution.on) + 1), 2 * half)

function level = peak_side_lobe(sol, pair_pattern)
edge = ones(size(sol.on, 1), 1);
on = [sol.on, edge];  % the edge element is always on
af = abs(on * pair_pattern');  % the pattern of each design, one row per design
% the main beam ends at the first null, where the pattern starts to rise again
rising = af(:, 2:end) > af(:, 1:end - 1);
[~, first_null] = max(rising, [], 2);
outside = (1:size(af, 2)) > first_null;
side_lobes = max(af .* outside, [], 2);
level = 20 * log10(side_lobes ./ af(:, 1));
end
