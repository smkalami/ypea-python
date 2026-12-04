codes = [0.7, 0.1, 0.4, 0.9, 0.2];  % one solution, five codes
disp(ypea.Integer("n", shape=5, lb=1, ub=6).decode(codes))
disp(ypea.Binary("b", shape=5).decode(codes))
