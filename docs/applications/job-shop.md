# Job shop scheduling

A workshop has several machines and a list of jobs. Each job is a fixed sequence of operations, and each operation needs one machine for a known time. A machine does one operation at a time, and a job does one operation at a time. The goal is the shortest *makespan*: the time when the last job ends.

<figure markdown="span">
  ![A schedule of 3 jobs on 3 machines as a Gantt chart](../assets/figures/sketch-job-shop.svg)
  <figcaption>A schedule of 3 jobs on 3 machines. Each bar is one operation. J1 runs on M1 from 0 to 3, on M2 from 3 to 5 and on M3 from 5 to 7. J3 finishes last, at time 9, so the makespan is 9.</figcaption>
</figure>

Job shop scheduling is one of the hardest classic combinatorial problems. This example solves two well known instances of Fisher and Thompson (1963):

| Instance | Jobs | Machines | Operations | Optimal makespan |
|---|---|---|---|---|
| ft06 | 6 | 6 | 36 | 55 |
| ft10 | 10 | 10 | 100 | 930 (proved by Carlier and Pinson, 1989) |

The data come from OR-Library (J. E. Beasley, MIT license).

## The model

A solution is an order of all operations: one `Permutation` variable with one item per operation. Item `i` belongs to job `i % n_jobs`, and the k-th item of a job in the order is its k-th operation. So every permutation gives a valid schedule, and no constraints are needed.

The objective builds the schedule by going through the order. Each operation starts as early as possible: after the previous operation of its job, in the first idle gap on its machine that is long enough. Filling the gaps gives much shorter schedules than adding each operation at the end of its machine's queue.

```python
import numpy as np
import ypea

# ft06: each row is one job, as pairs of (machine, processing time) in the order the job needs them
FT06 = """
2 1  0 3  1 6  3 7  5 3  4 6
1 8  2 5  4 10 5 10 0 10 3 4
2 5  3 4  5 8  0 9  1 1  4 7
1 5  0 5  2 5  3 3  4 8  5 9
2 9  1 3  4 5  5 4  0 3  3 1
1 3  3 3  5 9  0 10 4 4  2 1
"""

rows = []
for line in FT06.strip().splitlines():
    rows.append(line.split())
rows = np.array(rows, dtype=int)
machines = rows[:, 0::2]
times = rows[:, 1::2]
n_jobs, n_machines = machines.shape


def makespan(sol):
    job_ready = np.zeros(n_jobs)
    next_op = np.zeros(n_jobs, dtype=int)
    busy = []  # for each machine, its (start, end) intervals in time order
    for _ in range(n_machines):
        busy.append([])

    for item in sol.order:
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
        job_ready[job] = start + time
        next_op[job] += 1
    return job_ready.max()


problem = ypea.Problem(
    ypea.Permutation("order", n=n_jobs * n_machines),
    makespan,
    name="ft06",
    optimum=55,
)
result = ypea.ILS(max_nfe=20_000).solve(problem, seed=1)
print(result.summary())
```

```text
ILS on ft06
  best objective value: 55
  error: 0
  feasible: True (violation 0)
  evaluations: 20000, iterations: 16, time: 2.28 s, stopped by: max_nfe
```

Iterated local search finds the optimal makespan of 55 in about two seconds. The full script, `examples/applications/job_shop.py`, also solves ft10 and draws the Gantt chart below.

## Results

Five algorithms that suit permutations, each with 10 seeded runs: 20 000 evaluations on ft06 and 300 000 on ft10. GA and SA use the [native permutation operators](../guide/operators.md) (`space="native"`). The gap is the distance of the best run from the optimum.

| Instance | Algorithm | Best | Mean | Worst | Gap of best |
|---|---|---|---|---|---|
| ft06 | GA | 55 | 55.0 | 55 | 0.0% |
| ft06 | SA | 55 | 55.2 | 57 | 0.0% |
| ft06 | HC | 55 | 55.0 | 55 | 0.0% |
| ft06 | ILS | 55 | 55.0 | 55 | 0.0% |
| ft06 | VNS | 55 | 55.3 | 58 | 0.0% |
| ft10 | GA | 972 | 1010.4 | 1055 | 4.5% |
| ft10 | SA | 947 | 971.2 | 998 | 1.8% |
| ft10 | HC | 966 | 977.9 | 985 | 3.9% |
| ft10 | ILS | 945 | 964.1 | 978 | 1.6% |
| ft10 | VNS | 956 | 967.9 | 981 | 2.8% |

<figure markdown="span">
  ![Gantt chart of the ILS schedule for ft10 with seed 1, makespan 949](../assets/figures/job-shop-ft10.svg)
  <figcaption>The ft10 schedule of ILS with seed 1: makespan 949, 2.0 percent above the optimum of 930. It is a separate run from the 10 of the table, whose best is 945. Each row is a machine, and each bar is one operation, labeled with its job where it fits.</figcaption>
</figure>

All five find the optimum of ft06, most of them in every run. ft10 is much harder. ILS does best, with a best run 1.6 percent above the optimum and an average about 4 percent above it, followed by SA and VNS. The local search methods ([ILS](../algorithms/ils.md), [VNS](../algorithms/vns.md), [hill climbing](../algorithms/hill-climbing.md)) work well here because a small change to the order, such as swapping two operations, usually changes the schedule only a little. For the last few percent, specialized methods (tabu search on the critical path, constraint programming) are stronger: ypea is a general toolbox, and this example shows how far the general methods get.

## Try it on your own data

Replace the rows of the data with your jobs: one row per job, pairs of (machine, time) in the order the job needs them, with machines numbered from 0. Every job must use every machine once. For a job that skips machines, give those operations a time of 0.
