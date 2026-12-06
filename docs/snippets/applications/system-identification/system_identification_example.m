% the data, from the data files of the examples. A slowly changing random input u drives the
% true system, unknown to the search:
%   y(t) = 0.7 y(t-1) + u(t-1) - u(t-2) + 0.3 y(t-1) u(t-1) - 0.2 y(t-2)^2 + noise
toolbox = fileparts(fileparts(which("ypea.Problem")));  % the folder that holds +ypea and examples
folder = fullfile(toolbox, "examples", "applications", "data");
estimation = readmatrix(fullfile(folder, "system_identification_estimation.csv"), NumHeaderLines=1);  % u, y
u = estimation(:, 1);
y = estimation(:, 2);
n = numel(y);  % 500 samples

% the candidate terms: a constant, lags 1 to 3, and all products and squares of the lags
max_lag = 3;
keys = strings(1, 0);
signals = zeros(n - max_lag, 0);
for lag = 1:max_lag
    keys(end + 1) = "y(t-" + lag + ")";
    signals(:, end + 1) = y(max_lag - lag + 1:n - lag);
end
for lag = 1:max_lag
    keys(end + 1) = "u(t-" + lag + ")";
    signals(:, end + 1) = u(max_lag - lag + 1:n - lag);
end
names = ["1", keys];
regressors = [ones(n - max_lag, 1), signals];  % one column per candidate term
for i = 1:numel(keys)
    for j = i:numel(keys)
        if i == j
            names(end + 1) = keys(i) + "^2";
        else
            names(end + 1) = keys(i) + "*" + keys(j);
        end
        regressors(:, end + 1) = signals(:, i) .* signals(:, j);
    end
end
target = y(max_lag + 1:end);  % the outputs to explain

problem = ypea.Problem( ...
    vars=ypea.Binary("terms", shape=numel(names)), ...
    objective=@(sol) bic(sol.terms, regressors, target), ...
    name="28 candidates");
result = ypea.GA(max_nfe=3000, space="native").solve(problem, seed=1);
disp(result.summary())

chosen = names(result.best.solution.terms == 1);
disp("terms: " + strjoin(chosen, ", "))

function value = bic(terms, regressors, target)
chosen = terms == 1;  % the chosen columns
k = sum(chosen);
residual = target;
if k > 0
    coefficients = lsqminnorm(regressors(:, chosen), target);  % least squares
    residual = target - regressors(:, chosen) * coefficients;
end
m = numel(target);
value = m * log(residual' * residual / m) + k * log(m);
end
