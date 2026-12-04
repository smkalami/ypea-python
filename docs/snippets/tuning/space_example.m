names = ["rastrigin", "ellipsoid", "rosenbrock", "ackley"];
train = {};
for name = names
    train{end + 1} = ypea.benchmarks.problem(name, 10, shift=true, rotate=true, seed=1); %#ok<SAGROW>
end

space = ypea.tuning.Space(struct( ...
    "crossover_prob", ypea.tuning.real(0.5, 1.0), ...
    "pop_size", ypea.tuning.integer(20, 200, log=true), ...
    "base_vector", ypea.tuning.categorical("rand", "best")));
fixed = struct("beta_min", 0.3, "beta_max", 0.7);
result = ypea.tuning.tune(@ypea.DE, train, 1000, space=space, fixed=fixed);
disp(result.summary())
