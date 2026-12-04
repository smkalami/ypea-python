problems = ypea.benchmarks.cec2022(20);
optima = zeros(1, 4);
for k = 1:4
    optima(k) = problems{k}.optimum;
end
disp(optima)
