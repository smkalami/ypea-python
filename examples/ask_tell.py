"""Evaluate the solutions yourself: the ask and tell interface.

The algorithm asks for a batch of solutions, you evaluate them anywhere (a lab, a
cluster job, a simulator), and you tell it the values. Here a function that handles a
whole batch at once stands in for the outside evaluation. Run it as

    python ask_tell.py

It prints the progress, the best design, and checks that solve() gives the same result.
"""

import ypea


def simulate(designs):
    """Stand in for an outside evaluation: the cost of each design, and its constraint.

    Minimize (x - 2)^2 + (y - 1)^2 subject to x + y <= 2 (the optimum is x = 1.5, y = 0.5).
    """
    values = []
    for d in designs:
        cost = (d.x - 2) ** 2 + (d.y - 1) ** 2
        constraint = d.x + d.y - 2
        values.append((cost, constraint))
    return values


# no objective: the solutions are evaluated outside the toolbox
variables = [
    ypea.Real("x", lb=-5, ub=5),
    ypea.Real("y", lb=-5, ub=5),
]
problem = ypea.Problem(variables, objective=None, name="design")

run = ypea.DE(max_nfe=2000, pop_size=20).ask_tell(problem, seed=1)
batches = 0
while not run.done:
    designs = run.ask()  # a list of decoded solutions, and their codes in run.codes
    run.tell(simulate(designs))  # one (f, g) per solution, in the same order
    batches += 1
    if batches % 25 == 0:
        nfe = run.algorithm.nfe
        best = run.algorithm.best.obj_value
        print(f"batch {batches}: {nfe} evaluations, best f = {best:.6f}")

result = run.result()
print(result.summary())
s = result.best.solution
print(f"best design: x = {s.x:.4f}, y = {s.y:.4f}, f = {result.best.obj_value:.6f}")


# the same run with an objective gives the same result
def objective(design):
    return simulate([design])[0]


with_objective = ypea.Problem(problem.vars, objective, name="design")
same = ypea.DE(max_nfe=2000, pop_size=20).solve(with_objective, seed=1)
same_value = same.best.obj_value == result.best.obj_value
same_nfe = same.nfe == result.nfe
print("same as solve():", same_value and same_nfe)
