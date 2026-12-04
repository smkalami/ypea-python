"""Resource-constrained project scheduling: instance j6021_4 of PSPLIB, 60 activities.

A project has activities with known durations. An activity can start only when all its
predecessors have ended, and while it runs it needs a number of units of up to four renewable
resources (workers, machines), each with a fixed capacity per day. The goal is the shortest
makespan, the time when the last activity ends.

The critical path (precedence only) is 64 days, but the resources stretch the project to an
optimal makespan of 95. PSPLIB lists 95 as the best known makespan and as a lower bound
(found by Schutt, Feydy, Stuckey and Wallace), so 95 is optimal. The RCPLIB best known
solutions of Vanhoucke and Coelho give the same value.

Data: PSPLIB, R. Kolisch and A. Sprecher, "PSPLIB: a project scheduling problem library,"
European Journal of Operational Research 96, 1996, 205 to 216,
https://www.om-db.wi.tum.de/psplib/ (file j6021_4.sm of the j60 set).

    python examples/applications/project_scheduling.py            # solve the instance
    python examples/applications/project_scheduling.py out        # also save the schedule in out/
"""

import heapq
import sys
from functools import partial
from pathlib import Path

import numpy as np

import ypea

# PSPLIB j6021_4: one row per activity with its number, duration (days), the units it needs of
# each of the 4 resources, and its successors. Activities 1 and 62 mark the start and the end.
J6021_4 = """
  1   0   0  0  0  0  2 3 4
  2   3   7  0  0  0  5 9 11
  3   5   0  0 10  6  6 29 32
  4   8   8  0  7  0  13 21 33
  5   5   2  0  0  2  12 22
  6   7   0 10 10  0  7 16 17
  7   1   0  0  4  1  8 10 23
  8   8   0  2  0  5  14 36
  9   2   1  0  0  0  48
 10   3   0 10  0  0  60
 11   7   0  2 10  5  33
 12   9   0  0  4  4  14
 13   8   0  7 10  2  15 19
 14  10   9  0  0  0  27 30
 15   1   5  0  5  0  20 23 40
 16   7   0  6  8  0  22 37 46
 17   4   3  4  0  0  18 39 49
 18   3   8 10  1  9  27 31
 19   2   0  0  0  3  27 34
 20   7   5  8  0  4  22 47
 21   6   0  0  0  9  41
 22   8   0  0  0  4  43 45
 23   3   0  0  6  0  24 28 54
 24   7   3  0  0  0  25 26 31
 25   7   0  4  0 10  43 57
 26   7   0  0  3  6  44 45 55
 27   5   5  6  5  0  37 46 53
 28   4  10  0  0  3  39
 29   1   0 10  8  0  38
 30   5   0  4  0  6  35 38 49
 31   2   4  8  4  3  43
 32   6  10  4  2  0  52
 33  10   0  0  7  5  35
 34   3   4 10  0  0  42 59
 35   1   7  0  0  5  53
 36   6   0  6  2  0  37 38 50
 37   2   0  1  3  0  40 54
 38   8   7  0  0 10  54
 39   7  10  0 10  0  48 51
 40   1   8  8  0  5  41 45 47
 41   1   0  1  5  8  42 51 55
 42   2   0  0  0  8  52
 43   4   0  3  0  0  44
 44   7   0  0  2  0  48 53
 45   4   0  0  3  2  51 56
 46   3   5  0 10 10  50 56
 47   3   6 10 10  0  58
 48   7   9  0  0  4  50
 49   4   0  0  9  6  58
 50   1   2  0  0  8  61
 51   7   4  0  5  1  61
 52   3   3  0  0 10  56
 53   1   0  3  0  8  59
 54   9   0  7  0  0  60
 55   8   0  0  4  6  57 59
 56   3   0  0  0  2  57 58
 57   9   1  0  0  3  61
 58   3   0  8  0  8  60
 59   1   0  2  0  1  62
 60  10   0  2  0  2  62
 61   7   0  6  6  6  62
 62   0   0  0  0  0
"""
CAPACITY = [13, 15, 15, 14]
OPTIMUM = 95


class Project:
    """The activities of a project as plain Python lists, for fast loops (activity k is index k - 1)."""

    def __init__(self, text, capacity):
        self.duration = []
        self.demand = []
        self.successors = []
        for line in text.strip().splitlines():
            numbers = line.split()
            self.duration.append(int(numbers[1]))
            self.demand.append([int(numbers[2]), int(numbers[3]), int(numbers[4]), int(numbers[5])])
            successors = []
            for number in numbers[6:]:
                successors.append(int(number) - 1)
            self.successors.append(successors)
        self.capacity = capacity
        self.n = len(self.duration)
        self.predecessors = []
        for _ in range(self.n):
            self.predecessors.append([])
        for j in range(self.n):
            for k in self.successors[j]:
                self.predecessors[k].append(j)


def serial_sgs(priority, project, backward=False):
    """Start times from the serial schedule generation scheme (Kolisch 1996).

    The activities are scheduled one at a time. The next one is the activity with the lowest
    priority among those whose predecessors are all scheduled, and it starts as early as its
    predecessors and the free resources allow. With backward=True the arrows are reversed: the
    project is scheduled from its end, and the start times are in reversed time.
    """
    before = project.successors if backward else project.predecessors
    after = project.predecessors if backward else project.successors
    duration = project.duration
    demand = project.demand
    horizon = sum(duration)  # no activity starts later than this
    free = []  # free[r][day]: units of resource r still free on that day
    for units in project.capacity:
        free.append([units] * horizon)

    start = [0] * project.n
    waiting = []  # for each activity, how many activities before it are not yet scheduled
    eligible = []  # a heap of (priority, activity) for the activities that can be scheduled now
    for j in range(project.n):
        waiting.append(len(before[j]))
        if waiting[j] == 0:
            heapq.heappush(eligible, (priority[j], j))

    while eligible:
        _, j = heapq.heappop(eligible)
        t = 0
        for i in before[j]:
            t = max(t, start[i] + duration[i])
        day = t
        while day < t + duration[j]:  # check each day of the activity, and start again after a shortage
            fits = True
            for r in range(len(free)):
                if demand[j][r] > free[r][day]:
                    fits = False
                    break
            if fits:
                day += 1
            else:
                t = day + 1
                day = t
        for r in range(len(free)):
            for day in range(t, t + duration[j]):
                free[r][day] -= demand[j][r]
        start[j] = t
        for k in after[j]:
            waiting[k] -= 1
            if waiting[k] == 0:
                heapq.heappush(eligible, (priority[k], k))
    return start


def schedule(order, project):
    """Start times of all activities from an order of the 60 real activities.

    Item i of the order is activity i + 2, and its position is its priority in the serial
    scheme. Then one pass of forward and backward improvement (Valls et al. 2005) shifts every
    activity as late as possible, latest finish first, and back as early as possible, earliest
    start first. This never makes the schedule longer and often makes it shorter.
    """
    n = project.n
    priority = [0] * n  # the start of the project first and its end last
    for position, item in enumerate(order):
        priority[item + 1] = position + 1
    priority[n - 1] = n
    start = serial_sgs(priority, project)

    latest_finish_first = []
    for j in range(n):
        latest_finish_first.append(-(start[j] + project.duration[j]))
    reversed_start = serial_sgs(latest_finish_first, project, backward=True)

    end = max(reversed_start)
    earliest_start_first = []
    for j in range(n):
        earliest_start_first.append(end - reversed_start[j] - project.duration[j])
    return serial_sgs(earliest_start_first, project)


def latest_finish(project):
    """The latest finish time of each activity when the project ends with its critical path."""
    earliest_start = [0] * project.n
    for j in range(project.n):  # PSPLIB numbers the activities so that predecessors come first
        for i in project.predecessors[j]:
            earliest_start[j] = max(earliest_start[j], earliest_start[i] + project.duration[i])
    finish = [earliest_start[-1]] * project.n
    for j in range(project.n - 1, -1, -1):
        for k in project.successors[j]:
            finish[j] = min(finish[j], finish[k] - project.duration[k])
    return finish


def sampled_orders(project, count, seed):
    """Activity orders from regret-based biased random sampling (Kolisch 1995).

    Each order is built one activity at a time among those whose predecessors are already in
    it. An activity with an early latest finish time is more likely to come next: its weight is
    1 plus the gap between its latest finish and the latest one among the candidates.
    """
    rng = np.random.default_rng(seed)
    finish = latest_finish(project)
    orders = []
    for _ in range(count):
        waiting = []
        for j in range(project.n):
            waiting.append(len(project.predecessors[j]))
        candidates = [0]
        order = []
        while candidates:
            weights = []
            for j in candidates:
                weights.append(finish[j])
            weights = max(weights) - np.array(weights) + 1
            weights = weights / weights.sum()
            j = candidates.pop(rng.choice(len(candidates), p=weights))
            if 0 < j < project.n - 1:
                order.append(j - 1)  # item j - 1 is activity j + 1
            for k in project.successors[j]:
                waiting[k] -= 1
                if waiting[k] == 0:
                    candidates.append(k)
        orders.append({"order": np.array(order)})
    return orders


def makespan(sol, project):
    start = schedule(sol.order.tolist(), project)
    return start[-1]  # the start of the end activity


def make_problem():
    project = Project(J6021_4, CAPACITY)
    return ypea.Problem(
        ypea.Permutation("order", n=project.n - 2),
        partial(makespan, project=project),
        name="j6021_4",
        optimum=OPTIMUM,
        info={"project": project},
    )


def plot_schedule(problem, result):
    """The use of each resource per day in the best schedule, at or below its capacity."""
    import matplotlib.pyplot as plt

    project = problem.info["project"]
    start = schedule(result.best.solution.order.tolist(), project)
    end = start[-1]
    days = np.arange(end)
    colors = plt.colormaps["tab10"]

    fig, axes = plt.subplots(len(project.capacity), 1, figsize=(8, 6), sharex=True)
    for r, ax in enumerate(axes):
        use = np.zeros(end)
        for j in range(project.n):
            use[start[j]:start[j] + project.duration[j]] += project.demand[j][r]
        ax.bar(days, use, width=1.0, align="edge", color=colors(r), alpha=0.7)
        ax.axhline(project.capacity[r], color="black", linestyle="--", linewidth=1)
        ax.text(end, project.capacity[r], f" capacity {project.capacity[r]}", va="center")
        ax.set_ylim(0, max(project.capacity) + 2)
        ax.set_ylabel(f"resource {r + 1}")
    axes[-1].set_xlim(0, end)
    axes[-1].set_xticks(list(range(0, end - 10, 20)) + [end])  # the last tick is the project end
    axes[-1].set_xlabel("day")
    fig.supylabel("units in use per day", fontsize=10)
    axes[0].set_title(f"{problem.name}: {end}-day schedule")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    problem = make_problem()
    start = sampled_orders(problem.info["project"], 100, seed=0)
    alg = ypea.GA(space="native", x0=start, max_nfe=20_000)
    result = alg.solve(problem, seed=3)
    gap = 100 * (result.best.obj_value - problem.optimum) / problem.optimum
    print(f"{problem.name}: makespan {result.best.obj_value:g}, optimum {problem.optimum}, gap {gap:.1f}%")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fig = plot_schedule(problem, result)
        fig.savefig(out / "project-schedule.png")
