problem = ypea.benchmarks.problem("rastrigin", 10);

stages = {
    ypea.DE()
    ypea.CMAES()
    };

alg = ypea.Sequence(stages, shares=[0.7 0.3], max_nfe=50000);
result = alg.solve(problem, seed=1);
disp(result.summary())
ran = result.extra.stages;
for k = 1:numel(ran)
    stage = ran(k);
    fprintf("%s %d %d %s\n", stage.algorithm, stage.start_nfe, stage.end_nfe, stage.stop_reason);
end
