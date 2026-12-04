n = 6;
n_vertices = n * n;
neighbors = cell(1, n_vertices);
for a = 1:n_vertices
    neighbors{a} = [];
    for b = 1:n_vertices
        row_a = floor((a - 1) / n);
        col_a = mod(a - 1, n);
        row_b = floor((b - 1) / n);
        col_b = mod(b - 1, n);
        attack = row_a == row_b || col_a == col_b || abs(row_a - row_b) == abs(col_a - col_b);
        if a ~= b && attack
            neighbors{a}(end + 1) = b;
        end
    end
end

% DSATUR: color next the square whose neighbors use the most distinct colors
color = zeros(1, n_vertices);  % 0: not colored yet
for step = 1:n_vertices
    best = 0;
    best_key = [0 0];
    for v = 1:n_vertices
        if color(v) == 0
            key = [numel(neighbor_colors(v, color, neighbors)), numel(neighbors{v})];  % ties: more neighbors first
            larger = key(1) > best_key(1) || (key(1) == best_key(1) && key(2) > best_key(2));
            if best == 0 || larger
                best = v;
                best_key = key;
            end
        end
    end
    used = neighbor_colors(best, color, neighbors);
    c = 1;
    while ismember(c, used)  % the lowest color no neighbor has
        c = c + 1;
    end
    color(best) = c;
end
fprintf("DSATUR uses %d colors\n", max(color))

function used = neighbor_colors(v, color, neighbors)
% The colors already given to the neighbors of v.
used = unique(color(neighbors{v}));
used = used(used > 0);
end
