problem = ypea.Problem(vars=ypea.Real("x", shape=5, lb=0, ub=1), objective=@zdt1_like, n_obj=2);
result = ypea.RandomSearch(max_nfe=5000).solve(problem, seed=1);
front = result.front;
disp(length(front))
disp(round(front.obj_values(1:3, :), 3))
first = front.at(1);
disp(round(first.solution.x, 3))
disp(round(first.obj_value, 3))
disp(first.feasible)

function f = zdt1_like(sol)
x = sol.x;
g = 1 + 9 * mean(x(2:end));
f = [x(1), g * (1 - sqrt(x(1) / g))];
end
