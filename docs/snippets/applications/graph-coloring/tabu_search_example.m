n = 6;  % queen6_6: a 6 by 6 board, 36 squares
k = 7;  % the number of colors

% two squares are neighbors when a queen on one attacks the other
edges = zeros(0, 2);
for a = 1:n * n
    for b = a + 1:n * n
        row_a = floor((a - 1) / n);
        col_a = mod(a - 1, n);
        row_b = floor((b - 1) / n);
        col_b = mod(b - 1, n);
        if row_a == row_b || col_a == col_b || abs(row_a - row_b) == abs(col_a - col_b)
            edges(end + 1, :) = [a, b];
        end
    end
end

problem = ypea.Problem( ...
    vars=ypea.Integer("color", shape=n * n, lb=1, ub=k), ...
    objective=@(sol) conflicts(sol, edges), ...
    vectorized=true, ...
    name="queen6_6, 7 colors", ...
    optimum=0);
alg = ypea.TabuSearch( ...
    moves=struct("color", "reset"), ...  % a move gives one square another color
    tenure=[2 10], ...
    max_nfe=200000, ...
    target=0);  % stop at the first coloring without conflicts
result = alg.solve(problem, seed=1);
disp(result.summary())
disp(reshape(result.best.solution.color, n, n)')  % squares are numbered row by row

function count = conflicts(sol, edges)
color = sol.color;  % (batch, 36): the color of each square in a batch of colorings
same = color(:, edges(:, 1)) == color(:, edges(:, 2));
count = sum(same, 2);
end
