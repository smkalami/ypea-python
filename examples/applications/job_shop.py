"""Job shop scheduling: ft06 and ft10 of Fisher and Thompson (1963).

Each job is a fixed sequence of operations, and each operation needs one machine for a given
time. A machine does one operation at a time. The goal is the shortest makespan, the time when
the last job ends. ft06 has 6 jobs on 6 machines (optimum 55), ft10 has 10 jobs on 10 machines
(optimum 930, proved by Carlier and Pinson 1989).

Data: OR-Library (J. E. Beasley, MIT license), file jobshop1.txt, contributed by D. C. Mattfeld
and R. J. M. Vaessens.

    python examples/applications/job_shop.py            # solve both instances
    python examples/applications/job_shop.py out        # also save a Gantt chart in out/
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

import ypea

# Each row is one job: pairs of (machine, processing time), in the order the job needs them.
FT06 = """
2 1  0 3  1 6  3 7  5 3  4 6
1 8  2 5  4 10 5 10 0 10 3 4
2 5  3 4  5 8  0 9  1 1  4 7
1 5  0 5  2 5  3 3  4 8  5 9
2 9  1 3  4 5  5 4  0 3  3 1
1 3  3 3  5 9  0 10 4 4  2 1
"""

FT10 = """
0 29 1 78 2 9  3 36 4 49 5 11 6 62 7 56 8 44 9 21
0 43 2 90 4 75 9 11 3 69 1 28 6 46 5 46 7 72 8 30
1 91 0 85 3 39 2 74 8 90 5 10 7 12 6 89 9 45 4 33
1 81 2 95 0 71 4 99 6 9  8 52 7 85 3 98 9 22 5 43
2 14 0 6  1 22 5 61 3 26 4 69 8 21 7 49 9 72 6 53
2 84 1 2  5 52 3 95 8 48 9 72 0 47 6 65 4 6  7 25
1 46 0 37 3 61 2 13 6 32 5 21 9 32 8 89 7 30 4 55
2 31 0 86 1 46 5 74 4 32 6 88 8 19 9 48 7 36 3 79
0 76 1 69 3 76 5 51 2 85 9 11 6 40 7 89 4 26 8 74
1 85 0 13 2 61 6 7  8 64 9 76 5 47 3 52 4 90 7 45
"""

INSTANCES = {
    "ft06": (FT06, 55),
    "ft10": (FT10, 930),
}


def read_instance(text):
    """The machine and the processing time of each operation, as two (jobs, machines) arrays."""
    rows = []
    for line in text.strip().splitlines():
        rows.append(line.split())
    rows = np.array(rows, dtype=int)
    machines = rows[:, 0::2]
    times = rows[:, 1::2]
    return machines, times


def schedule(order, machines, times):
    """Start time of every operation, from an order of operations.

    The order lists every operation once. Item i belongs to job i % n_jobs, and the k-th item of
    a job is its k-th operation. Each operation starts as early as possible: after the previous
    operation of its job, in the first idle gap on its machine that is long enough.
    """
    n_jobs, n_machines = machines.shape
    starts = np.zeros((n_jobs, n_machines))
    job_ready = np.zeros(n_jobs)
    next_op = np.zeros(n_jobs, dtype=int)
    busy = []  # for each machine, its (start, end) intervals in time order
    for _ in range(n_machines):
        busy.append([])

    for item in order:
        job = item % n_jobs
        op = next_op[job]
        machine = machines[job, op]
        time = times[job, op]

        start = job_ready[job]
        position = len(busy[machine])
        for i, (busy_start, busy_end) in enumerate(busy[machine]):
            if start + time <= busy_start:  # it fits in the idle gap before this interval
                position = i
                break
            start = max(start, busy_end)

        busy[machine].insert(position, (start, start + time))
        starts[job, op] = start
        job_ready[job] = start + time
        next_op[job] += 1
    return starts


def makespan(sol, machines, times):
    starts = schedule(sol.order, machines, times)
    return np.max(starts + times)


def make_problem(name):
    text, optimum = INSTANCES[name]
    machines, times = read_instance(text)
    n_operations = machines.size
    objective = partial(makespan, machines=machines, times=times)
    return ypea.Problem(
        ypea.Permutation("order", n=n_operations),
        objective,
        name=name,
        optimum=optimum,
    )


def plot_gantt(problem, result):
    """A Gantt chart of the best schedule, one row per machine and one color per job."""
    import matplotlib.pyplot as plt

    machines, times = read_instance(INSTANCES[problem.name][0])
    starts = schedule(result.best.solution.order, machines, times)
    n_jobs, n_machines = machines.shape
    colors = plt.colormaps["tab10"]

    makespan = result.best.obj_value
    fig, ax = plt.subplots(figsize=(9, 0.45 * n_machines + 1.2))
    for job in range(n_jobs):
        for op in range(n_machines):
            machine = machines[job, op]
            start = starts[job, op]
            fill = colors(job % 10)
            ax.barh(machine, times[job, op], left=start, color=fill, edgecolor="white", linewidth=0.5)
            if times[job, op] >= 0.03 * makespan:  # the job ID only where it fits
                brightness = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
                text_color = "black" if brightness > 0.5 else "white"
                ax.text(start + times[job, op] / 2, machine, f"J{job + 1}", ha="center", va="center", fontsize=8,
                        color=text_color)
            if start + times[job, op] == makespan:
                last_job = job
                last_machine = machine

    ax.axvline(makespan, color="gray", linewidth=1, linestyle="--")
    label = f"J{last_job + 1} on M{last_machine + 1} finishes at {makespan:g}"
    ax.annotate(label, (makespan, 0), xytext=(-6, 0), textcoords="offset points", ha="right", va="center")

    machine_names = []
    for m in range(n_machines):
        machine_names.append(f"M{m + 1}")
    ax.set_yticks(range(n_machines), machine_names)
    ax.invert_yaxis()
    ax.set_xlabel("time")
    ax.set_title(f"{problem.name}: makespan {makespan:g}")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    budgets = {
        "ft06": 20_000,
        "ft10": 300_000,
    }
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None

    for name, max_nfe in budgets.items():
        problem = make_problem(name)
        alg = ypea.ILS(max_nfe=max_nfe)
        result = alg.solve(problem, seed=1)
        gap = 100 * (result.best.obj_value - problem.optimum) / problem.optimum
        print(f"{name}: makespan {result.best.obj_value:g}, optimum {problem.optimum}, gap {gap:.1f}%")
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            fig = plot_gantt(problem, result)
            fig.savefig(out / f"{name}-gantt.png")
