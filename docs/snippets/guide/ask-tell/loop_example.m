% no objective: the solutions are evaluated outside the toolbox
problem = ypea.Problem( ...
    vars=ypea.Real("x", shape=5, lb=-10, ub=10), ...
    name="outside");

run = ypea.PSO(max_nfe=500).ask_tell(problem, seed=0);
while ~run.done
    solutions = run.ask();  % decoded solutions, as the objective would get them
    values = zeros(numel(solutions), 1);
    for i = 1:numel(solutions)
        values(i) = sum(solutions(i).x.^2);  % evaluate them anywhere
    end
    run.tell(values);  % one value per solution, in the same order
end
result = run.result();
fprintf("%d %s\n", result.nfe, result.stop_reason);
