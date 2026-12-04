registry = ypea.benchmarks.multi_registry();
b = registry([registry.name] == "wfg4");
[lb, ub] = b.bounds(4);
disp(b.default_dim(3))
disp(lb)
disp(ub)
disp(b.front)
