codes = [0.7, 0.1, 0.4, 0.9, 0.2];  % one solution, five codes
disp(ypea.Selection("s", n=5, k=2).decode(codes))
disp(ypea.BinarySelection("m", n=5, k=2).decode(codes))
