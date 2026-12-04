codes = [0.7, 0.1, 0.4, 0.9, 0.2];  % one solution, five codes
weights = ypea.FixedSum("w", shape=5, target=1);
disp(round(weights.decode(codes), 3))

rows = ypea.FixedSum("x", shape=[2 3], target=[5 10], dim=2);
x = rows.sample(ypea.Rng(1));
disp(round(x, 2))
disp(sum(x, 2))
