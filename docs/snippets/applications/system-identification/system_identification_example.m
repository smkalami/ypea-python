% the data, generated from a seed
generator = ypea.Rng(21);
n = 500;
u = zeros(n + 200, 1);  % a random input that changes slowly
for t = 2:n + 200
    u(t) = 0.98 * u(t - 1) + 0.1 * generator.standard_normal();
end
u = u(201:end);
noise = 0.05 * generator.standard_normal(n, 1);
y = zeros(n, 1);
for t = 3:n  % the true system, unknown to the search
    y(t) = 0.7 * y(t - 1) + u(t - 1) - u(t - 2) + 0.3 * y(t - 1) * u(t - 1) - 0.2 * y(t - 2)^2 + noise(t);
end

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
