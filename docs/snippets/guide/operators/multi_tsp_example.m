rng = ypea.Rng(5);
distances = cell(1, 2);  % two maps of 30 cities each
for k = 1:2
    cities = rng.random(30, 2) * 100;
    gaps_x = cities(:, 1) - cities(:, 1)';
    gaps_y = cities(:, 2) - cities(:, 2)';
    distances{k} = sqrt(gaps_x.^2 + gaps_y.^2);
end

tours = ypea.Problem( ...
    vars=ypea.Permutation("tour", 30), ...
    objective=@(sol) lengths(sol, distances), ...
    vectorized=true, ...
    n_obj=2, ...
    outputs=1);

spaces = ["encoded", "native"];
for space = spaces
    nsga = ypea.NSGAII(max_nfe=40000, space=space);
    result = nsga.solve(tours, seed=0);
    shortest = min(result.front.obj_values, [], 1);
    fprintf("%-8s shortest tours %s\n", space, mat2str(round(shortest, 1)));
end

function f = lengths(sol, distances)
tour = sol.tour;  % one tour per row
next_city = circshift(tour, -1, 2);
n = size(distances{1}, 1);
steps = tour + (next_city - 1) * n;  % linear indices of the legs
length_1 = sum(distances{1}(steps), 2);
length_2 = sum(distances{2}(steps), 2);
f = [length_1, length_2];
end
