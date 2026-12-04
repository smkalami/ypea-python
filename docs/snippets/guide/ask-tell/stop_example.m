problem = ypea.Problem(vars=ypea.Real("x", shape=5, lb=-10, ub=10));
run = ypea.GA(max_iter=100, pop_size=20).ask_tell(problem, seed=0);
for step = 1:5
    solutions = run.ask();
    values = zeros(numel(solutions), 1);
    for i = 1:numel(solutions)
        values(i) = sum(solutions(i).x.^2);
    end
    run.tell(values);
end
result = run.stop("out of lab time");
fprintf("%d %s\n", result.nfe, result.stop_reason);
