variables = {
    ypea.Permutation("tour", n=4)
    ypea.Integer("k", lb=0, ub=9)
    };

problem = ypea.Problem(vars=variables, objective=@(sol) 0);
code = problem.encode(struct("tour", [3 1 4 2], "k", 7));
disp(round(code, 3))
disp(problem.decode_one(code))
