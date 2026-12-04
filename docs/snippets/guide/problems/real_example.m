codes = [0.7, 0.1, 0.4, 0.9, 0.2];  % one solution, five codes
disp(ypea.Real("x", shape=5, lb=-10, ub=10).decode(codes))
