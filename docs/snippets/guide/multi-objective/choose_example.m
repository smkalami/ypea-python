problem = ypea.Problem(vars=ypea.Real("x", shape=5, lb=0, ub=1), objective=@zdt1_like, n_obj=2);
result = ypea.NSGAII(max_nfe=5000).solve(problem, seed=1);
front = result.front;

knee = front.at(front.knee());
compromise = front.at(front.compromise());
favor_first = front.at(front.by_weights([3 1]));

fprintf("%d\n", length(front));
fprintf("knee         %s\n", mat2str(round(knee.obj_value, 3)));
fprintf("compromise   %s\n", mat2str(round(compromise.obj_value, 3)));
fprintf("weights 3, 1 %s\n", mat2str(round(favor_first.obj_value, 3)));

function f = zdt1_like(sol)
x = sol.x;
g = 1 + 9 * mean(x(2:end));
f = [x(1), g * (1 - sqrt(x(1) / g))];
end
