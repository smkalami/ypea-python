"""Vehicle routing with time windows: Solomon's instance C101 with 25, 50 and 100 customers.

A fleet of vehicles leaves a depot, serves every customer once and comes back. Each vehicle
carries at most 200 units, and each customer must be served inside its time window: a vehicle
that comes early waits, and one that would come late cannot serve the customer. Service takes
90 time units, and travel time equals the Euclidean distance. The goal is the shortest total
distance.

Best known values with double precision distances: 191.81 with 3 vehicles (25 customers),
363.25 with 5 vehicles (50 customers) and 828.94 with 10 vehicles (100 customers, Rochat and
Taillard 1995). Exact methods (Kohl et al. 1999) proved 191.3, 362.4 and 827.3 with each arc
truncated to one decimal.

Data: M. M. Solomon, "Algorithms for the vehicle routing and scheduling problems with time
window constraints," Operations Research 35(2), 1987, 254 to 265. The 25 and 50 customer
instances are the first 25 and 50 customers of C101.

    python examples/applications/vrptw.py            # solve the three instances
    python examples/applications/vrptw.py out        # also save route maps in out/
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

import ypea

# Solomon C101: the depot (row 0) and 100 customers, with
# number, x, y, demand, ready time, due date, service time
C101 = """
  0  40  50   0    0  1236   0
  1  45  68  10  912   967  90
  2  45  70  30  825   870  90
  3  42  66  10   65   146  90
  4  42  68  10  727   782  90
  5  42  65  10   15    67  90
  6  40  69  20  621   702  90
  7  40  66  20  170   225  90
  8  38  68  20  255   324  90
  9  38  70  10  534   605  90
 10  35  66  10  357   410  90
 11  35  69  10  448   505  90
 12  25  85  20  652   721  90
 13  22  75  30   30    92  90
 14  22  85  10  567   620  90
 15  20  80  40  384   429  90
 16  20  85  40  475   528  90
 17  18  75  20   99   148  90
 18  15  75  20  179   254  90
 19  15  80  10  278   345  90
 20  30  50  10   10    73  90
 21  30  52  20  914   965  90
 22  28  52  20  812   883  90
 23  28  55  10  732   777  90
 24  25  50  10   65   144  90
 25  25  52  40  169   224  90
 26  25  55  10  622   701  90
 27  23  52  10  261   316  90
 28  23  55  20  546   593  90
 29  20  50  10  358   405  90
 30  20  55  10  449   504  90
 31  10  35  20  200   237  90
 32  10  40  30   31   100  90
 33   8  40  40   87   158  90
 34   8  45  20  751   816  90
 35   5  35  10  283   344  90
 36   5  45  10  665   716  90
 37   2  40  20  383   434  90
 38   0  40  30  479   522  90
 39   0  45  20  567   624  90
 40  35  30  10  264   321  90
 41  35  32  10  166   235  90
 42  33  32  20   68   149  90
 43  33  35  10   16    80  90
 44  32  30  10  359   412  90
 45  30  30  10  541   600  90
 46  30  32  30  448   509  90
 47  30  35  10 1054  1127  90
 48  28  30  10  632   693  90
 49  28  35  10 1001  1066  90
 50  26  32  10  815   880  90
 51  25  30  10  725   786  90
 52  25  35  10  912   969  90
 53  44   5  20  286   347  90
 54  42  10  40  186   257  90
 55  42  15  10   95   158  90
 56  40   5  30  385   436  90
 57  40  15  40   35    87  90
 58  38   5  30  471   534  90
 59  38  15  10  651   740  90
 60  35   5  20  562   629  90
 61  50  30  10  531   610  90
 62  50  35  20  262   317  90
 63  50  40  50  171   218  90
 64  48  30  10  632   693  90
 65  48  40  10   76   129  90
 66  47  35  10  826   875  90
 67  47  40  10   12    77  90
 68  45  30  10  734   777  90
 69  45  35  10  916   969  90
 70  95  30  30  387   456  90
 71  95  35  20  293   360  90
 72  53  30  10  450   505  90
 73  92  30  10  478   551  90
 74  53  35  50  353   412  90
 75  45  65  20  997  1068  90
 76  90  35  10  203   260  90
 77  88  30  10  574   643  90
 78  88  35  20  109   170  90
 79  87  30  10  668   731  90
 80  85  25  10  769   820  90
 81  85  35  30   47   124  90
 82  75  55  20  369   420  90
 83  72  55  10  265   338  90
 84  70  58  20  458   523  90
 85  68  60  30  555   612  90
 86  66  55  10  173   238  90
 87  65  55  20   85   144  90
 88  65  60  30  645   708  90
 89  63  58  10  737   802  90
 90  60  55  10   20    84  90
 91  60  60  10  836   889  90
 92  67  85  20  368   441  90
 93  65  85  40  475   518  90
 94  65  82  10  285   336  90
 95  62  80  30  196   239  90
 96  60  80  10   95   156  90
 97  60  85  30  561   622  90
 98  58  75  20   30    84  90
 99  55  80  10  743   820  90
100  55  85  20  647   726  90
"""

CAPACITY = 200

# best known total distance (double precision) and its number of vehicles, by number of customers
BEST_KNOWN = {
    25: (191.81, 3),
    50: (363.25, 5),
    100: (828.94, 10),
}


class Instance:
    """The depot and the first n customers of C101, as plain Python lists for fast loops."""

    def __init__(self, n_customers):
        rows = []
        for line in C101.strip().splitlines()[: n_customers + 1]:
            rows.append(line.split())
        rows = np.array(rows, dtype=float)
        self.n_customers = n_customers
        self.xy = rows[:, 1:3]
        self.distance = np.linalg.norm(self.xy[:, None, :] - self.xy[None, :, :], axis=2).tolist()
        self.demand = rows[:, 3].tolist()
        self.ready = rows[:, 4].tolist()
        self.due = rows[:, 5].tolist()
        self.service = rows[:, 6].tolist()


def split(order, data):
    """Cut a giant tour into routes with the shortest total distance (Prins 2004).

    The giant tour lists every customer once (customer c is item c - 1). A route serves a run
    of consecutive customers of the tour. It is allowed when its load fits the capacity, every
    customer is served by its due date (a vehicle that comes early waits), and the vehicle is
    back at the depot before it closes. The best cut is a shortest path over the tour
    positions. Returns the total distance and the routes.
    """
    n = len(order)
    d = data.distance
    best = [0.0] + [np.inf] * n  # best[j]: the shortest distance that serves the first j customers
    cut = [0] * (n + 1)  # cut[j]: where the last route of best[j] starts

    for i in range(n):  # a route that starts with the i-th customer of the tour
        load = 0.0
        time = 0.0
        length = 0.0
        previous = 0  # the depot
        for j in range(i, n):
            customer = order[j] + 1
            load += data.demand[customer]
            start = max(time + d[previous][customer], data.ready[customer])
            if load > CAPACITY or start > data.due[customer]:
                break  # more customers only make the route later and fuller
            time = start + data.service[customer]
            length += d[previous][customer]
            previous = customer
            if time + d[customer][0] > data.due[0]:
                break  # back at the depot too late
            total = best[i] + length + d[customer][0]
            if total < best[j + 1]:
                best[j + 1] = total
                cut[j + 1] = i

    routes = []
    j = n
    while j > 0:
        i = cut[j]
        route = []
        for item in order[i:j]:
            route.append(int(item) + 1)
        routes.insert(0, route)
        j = i
    return best[n], routes


def total_distance(sol, data):
    distance, routes = split(sol.order, data)
    return distance


def closeness(problem):
    """The ant heuristic: 1 / distance between two customers, for the next customer in the tour."""
    distance = np.array(problem.info["data"].distance)[1:, 1:]
    np.fill_diagonal(distance, np.inf)  # a customer never follows itself
    return {"order": 1 / distance}


def make_problem(n_customers):
    data = Instance(n_customers)
    return ypea.Problem(
        ypea.Permutation("order", n=n_customers),
        partial(total_distance, data=data),
        name=f"C101-{n_customers}",
        optimum=BEST_KNOWN[n_customers][0],
        info={"data": data},
    )


def plot_routes(problem, result):
    """A map of the best routes: the depot as a black square, one color per vehicle."""
    import matplotlib.pyplot as plt

    data = problem.info["data"]
    distance, routes = split(result.best.solution.order, data)
    xy = data.xy
    colors = plt.colormaps["tab10"]

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for k, route in enumerate(routes):
        stops = [0] + route + [0]
        color = colors(k % 10)
        ax.plot(xy[stops, 0], xy[stops, 1], "-o", color=color, markersize=4)
        # an arrow on the way out shows the visit order
        halfway = (xy[0] + xy[route[0]]) / 2
        arrow = {"arrowstyle": "-|>", "color": color, "mutation_scale": 15}
        ax.annotate("", xy=halfway, xytext=xy[0], arrowprops=arrow)
        # the vehicle name just beyond the customer farthest from the depot
        distances = np.linalg.norm(xy[route] - xy[0], axis=1)
        far = xy[route[np.argmax(distances)]]
        away = 14 * (far - xy[0]) / np.max(distances)
        ax.annotate(f"V{k + 1}", far, xytext=away, textcoords="offset points", color=color, fontsize=11,
                    fontweight="bold", ha="center", va="center")
    ax.plot(xy[0, 0], xy[0, 1], "s", color="black", markersize=10)
    ax.annotate("depot", xy[0], xytext=(8, -8), textcoords="offset points", va="top")
    ax.margins(0.1)  # room for the vehicle names
    ax.set_aspect("equal")
    ax.set_title(f"{problem.name}: distance {distance:.2f} with {len(routes)} vehicles")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    budgets = {
        25: 20_000,
        50: 50_000,
        100: 100_000,
    }
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None

    for n_customers, max_nfe in budgets.items():
        problem = make_problem(n_customers)
        alg = ypea.MMAS(heuristic=closeness, max_nfe=max_nfe)
        result = alg.solve(problem, seed=1)
        distance, routes = split(result.best.solution.order, problem.info["data"])
        best_distance, best_vehicles = BEST_KNOWN[n_customers]
        gap = 100 * (round(distance, 2) - best_distance) / best_distance  # best known values have two decimals
        print(f"{problem.name}: distance {distance:.2f} with {len(routes)} vehicles, "
              f"best known {best_distance} with {best_vehicles}, gap {gap:.2f}%")
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            fig = plot_routes(problem, result)
            fig.savefig(out / f"{problem.name}-routes.png")
