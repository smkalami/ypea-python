"""Water distribution network design: the cheapest pipe diameters that keep enough pressure.

Water flows by gravity from a reservoir through a looped network of pipes to the demand nodes.
Each pipe gets one diameter from a catalog. Wider pipes cost more, narrower pipes lose more head
to friction, and every node must keep a minimum pressure head. The flows in a looped network
depend on all the diameters at once, so each design is checked by solving the network's
hydraulic equations.

Two classic instances:

- the two-loop network (Alperovits and Shamir 1977): 8 pipes, 14 diameters, best known cost
  419 000 $,
- the Hanoi network (Fujiwara and Khang 1990): 34 pipes, 6 diameters, best known cost about
  6.081 million $.

Head losses follow the Hazen-Williams formula with the constant 10.667 (SI units, as in EPANET).
Published costs and feasibility depend on this constant, so results computed with another value
are not directly comparable.

Data: as reprinted in the benchmark collection of the Centre for Water Systems, University of
Exeter, and in Zhou, Gao and Simpson (2013, arXiv:1304.7622), checked against each other.

    python examples/applications/water_network.py         # solve both networks
    python examples/applications/water_network.py out     # also save a plot in out/
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

import ypea

OMEGA = 10.667  # Hazen-Williams constant for SI units: Q in m3/s, D and L in m
FLOW_EXPONENT = 1.852
DIAMETER_EXPONENT = 4.871
INCH = 0.0254  # m

# ---------------------------------------------------------------- the two-loop network

TWO_LOOP_NODES = """
2 100 150
3 100 160
4 120 155
5 270 150
6 330 165
7 200 160
"""  # node, demand (m3/h), ground elevation (m)

TWO_LOOP_PIPES = """
1 1 2 1000
2 2 3 1000
3 2 4 1000
4 4 5 1000
5 4 6 1000
6 6 7 1000
7 3 5 1000
8 5 7 1000
"""  # pipe, from node, to node, length (m)

TWO_LOOP_CATALOG = """
1 2
2 5
3 8
4 11
6 16
8 23
10 32
12 50
14 60
16 90
18 130
20 170
22 300
24 550
"""  # diameter (inches), cost ($ per m)

# ---------------------------------------------------------------- the Hanoi network

HANOI_NODES = """
2 890 0
3 850 0
4 130 0
5 725 0
6 1005 0
7 1350 0
8 550 0
9 525 0
10 525 0
11 500 0
12 560 0
13 940 0
14 615 0
15 280 0
16 310 0
17 865 0
18 1345 0
19 60 0
20 1275 0
21 930 0
22 485 0
23 1045 0
24 820 0
25 170 0
26 900 0
27 370 0
28 290 0
29 360 0
30 360 0
31 105 0
32 805 0
"""

HANOI_PIPES = """
1 1 2 100
2 2 3 1350
3 3 4 900
4 4 5 1150
5 5 6 1450
6 6 7 450
7 7 8 850
8 8 9 850
9 9 10 800
10 10 11 950
11 11 12 1200
12 12 13 3500
13 10 14 800
14 14 15 500
15 15 16 550
16 17 16 2730
17 18 17 1750
18 19 18 800
19 3 19 400
20 3 20 2200
21 20 21 1500
22 21 22 500
23 20 23 2650
24 23 24 1230
25 24 25 1300
26 26 25 850
27 27 26 300
28 16 27 750
29 23 28 1500
30 28 29 2000
31 29 30 1600
32 30 31 150
33 32 31 860
34 25 32 950
"""

HANOI_CATALOG = """
12 45.726
16 70.400
20 98.387
24 129.333
30 180.748
40 278.280
"""  # cost 1.1 D^1.5 $ per m, with D in inches

# drawing positions of the nodes (not to scale), the reservoir is node 1
TWO_LOOP_LAYOUT = """
1 2 0
2 1 0
3 0 0
4 1 -1
5 0 -1
6 1 -2
7 0 -2
"""

HANOI_LAYOUT = """
1 5.4 1.4
2 5.0 1.6
3 5.0 2.6
4 5.9 2.6
5 6.9 2.6
6 8.1 2.6
7 8.1 3.2
8 8.1 4.2
9 8.1 5.1
10 7.3 5.1
11 7.3 5.8
12 7.3 6.7
13 5.6 6.7
14 6.5 5.1
15 5.7 5.1
16 5.0 5.1
17 5.0 4.4
18 5.0 3.9
19 5.0 3.2
20 3.6 2.6
21 3.6 1.3
22 3.6 0.9
23 2.0 2.6
24 2.0 4.1
25 2.0 5.1
26 3.1 5.1
27 3.9 5.1
28 0.8 2.6
29 -0.6 2.6
30 -0.6 4.4
31 -0.5 5.1
32 0.5 5.1
"""

LAYOUTS = {"two-loop": TWO_LOOP_LAYOUT, "hanoi": HANOI_LAYOUT}

INSTANCES = {
    # name: nodes, pipes, catalog, reservoir head (m), best known cost ($)
    "two-loop": (TWO_LOOP_NODES, TWO_LOOP_PIPES, TWO_LOOP_CATALOG, 210.0, 419_000),
    "hanoi": (HANOI_NODES, HANOI_PIPES, HANOI_CATALOG, 100.0, 6_081_119),
}
RESERVOIR = 1  # node 1 is the reservoir in both networks
MIN_PRESSURE = 30.0  # m above ground, at every demand node
# Hanoi pipes whose diameter label would touch the label of a joining pipe
LABEL_SIDE = {(9, 10): "below", (3, 4): "below", (2, 3): "left"}
ROUGHNESS = 130.0  # Hazen-Williams C of every pipe


def read_table(text):
    rows = []
    for line in text.strip().splitlines():
        rows.append(line.split())
    return np.array(rows, dtype=float)


class Network:
    """The data of one instance, in SI units, and the node-pipe incidence matrix."""

    def __init__(self, name):
        nodes, pipes, catalog, reservoir_head, best_known = INSTANCES[name]
        nodes, pipes, catalog = read_table(nodes), read_table(pipes), read_table(catalog)
        self.name = name
        self.best_known = best_known
        self.reservoir_head = reservoir_head
        self.node_ids = nodes[:, 0].astype(int)
        self.demand = nodes[:, 1] / 3600  # m3/s
        self.elevation = nodes[:, 2]
        self.start = pipes[:, 1].astype(int)
        self.end = pipes[:, 2].astype(int)
        self.length = pipes[:, 3]
        self.diameters_inch = catalog[:, 0]
        self.diameters = catalog[:, 0] * INCH  # m
        self.unit_cost = catalog[:, 1]  # $ per m

        # incidence: -1 where a pipe starts at a demand node, +1 where it ends
        n_pipes, n_nodes = len(pipes), len(nodes)
        self.incidence = np.zeros((n_pipes, n_nodes))
        self.reservoir_term = np.zeros(n_pipes)  # the fixed head at the start or end of each pipe
        for k in range(n_pipes):
            for node, sign in [(self.start[k], -1.0), (self.end[k], 1.0)]:
                if node == RESERVOIR:
                    self.reservoir_term[k] = sign * reservoir_head
                else:
                    i = np.flatnonzero(self.node_ids == node)[0]
                    self.incidence[k, i] = sign


def solve_hydraulics(net, diameters, tol=1e-9, max_iter=50):
    """Heads at the demand nodes and flows in the pipes, for a batch of designs.

    diameters has shape (n, pipes), in m. This is the global gradient algorithm of Todini and
    Pilati (1988): Newton's method on the head loss of every pipe and the flow balance of every
    node, where each step needs one linear solve with the node heads as unknowns.
    """
    A = net.incidence  # (pipes, nodes)
    resistance = OMEGA * net.length / (ROUGHNESS**FLOW_EXPONENT * diameters**DIAMETER_EXPONENT)
    flow = 0.25 * np.pi * diameters**2  # start with a velocity of 1 m/s
    heads = np.full((len(diameters), A.shape[1]), net.reservoir_head)
    for _ in range(max_iter):
        abs_flow = np.maximum(np.abs(flow), 1e-8)
        loss = resistance * abs_flow ** (FLOW_EXPONENT - 1) * flow  # Hazen-Williams head loss
        slope = FLOW_EXPONENT * resistance * abs_flow ** (FLOW_EXPONENT - 1)  # its derivative
        # each pipe: head loss = head at its start - head at its end
        pipe_error = loss + heads @ A.T + net.reservoir_term
        # each node: inflow - outflow = demand
        node_error = flow @ A - net.demand

        matrix = (A.T / slope[:, None, :]) @ A  # A^T diag(1 / slope) A for each design
        rhs = node_error - (pipe_error / slope) @ A
        head_step = np.linalg.solve(matrix, rhs[..., None])[..., 0]
        flow_step = -(pipe_error + head_step @ A.T) / slope
        heads = heads + head_step
        flow = flow + flow_step
        converged = np.max(np.abs(flow_step), axis=1) < tol
        if np.all(converged):
            break
    heads[~converged] = -np.inf  # never happened in tests, but a design without a solution must not pass
    return heads, flow


def design_cost(choice, net):
    """Cost in $ of a batch of designs: choice has shape (n, pipes), indices into the catalog."""
    return np.sum(net.unit_cost[choice] * net.length, axis=1)


def pressures(choice, net):
    """Pressure head (m above ground) at every demand node, for a batch of designs."""
    heads, _ = solve_hydraulics(net, net.diameters[choice])
    return heads - net.elevation


def network_cost(sol, net):
    cost = design_cost(sol.d, net)
    deficit = MIN_PRESSURE - pressures(sol.d, net)  # <= 0 where the pressure is enough
    return cost, deficit


def make_problem(name):
    net = Network(name)
    return ypea.Problem(
        ypea.Integer("d", shape=len(net.length), lb=0, ub=len(net.diameters) - 1),
        partial(network_cost, net=net),
        vectorized=True,
        name=name,
        optimum=net.best_known,
        info={"network": net},
    )


def plot_network(problem, result):
    """The best design: line width by pipe diameter, node color by pressure head, the lowest node ringed."""
    import matplotlib.pyplot as plt

    net = problem.info["network"]
    choice = np.asarray(result.best.solution.d)
    pressure = pressures(choice[None], net)[0]
    position = {}
    for node, x, y in read_table(LAYOUTS[net.name]):
        position[int(node)] = (x, y)

    fig, ax = plt.subplots(figsize=(7.5, 5.5) if net.name == "hanoi" else (5.5, 4.5))
    largest = net.diameters_inch[-1]
    for k in range(len(net.length)):
        (x1, y1), (x2, y2) = position[net.start[k]], position[net.end[k]]
        inches = net.diameters_inch[choice[k]]
        ax.plot([x1, x2], [y1, y2], color="tab:blue", linewidth=1 + 9 * inches / largest, solid_capstyle="round",
                zorder=1)
        # the diameter beside the pipe: above a level pipe, right of a steep one,
        # and with a leader line below the short pipe from the reservoir
        # (LABEL_SIDE moves three Hanoi labels away from a joining pipe's label)
        if RESERVOIR in (net.start[k], net.end[k]):
            offset, align, leader = (-6, -22), "right", {"arrowstyle": "-", "color": "gray"}
        elif LABEL_SIDE.get((net.start[k], net.end[k])) == "below":
            offset, align, leader = (0, -8), "center", None
        elif LABEL_SIDE.get((net.start[k], net.end[k])) == "left":
            offset, align, leader = (-8, 0), "right", None
        elif abs(x2 - x1) > abs(y2 - y1):
            offset, align, leader = (0, 7), "center", None
        else:
            offset, align, leader = (8, 0), "left", None
        ax.annotate(f'{inches:g}"', ((x1 + x2) / 2, (y1 + y2) / 2), xytext=offset, textcoords="offset points",
                    fontsize=8, ha=align, va="center", arrowprops=leader)

    x, y = position[RESERVOIR]
    ax.plot(x, y, "s", markersize=14, color="tab:gray", zorder=5)
    ax.annotate("reservoir", (x, y), xytext=(12, 0), textcoords="offset points", va="center")
    xs = []
    ys = []
    for node in net.node_ids:
        xs.append(position[node][0])
        ys.append(position[node][1])
    dots = ax.scatter(xs, ys, c=pressure, cmap="viridis", vmin=MIN_PRESSURE, vmax=MIN_PRESSURE + 25, s=60,
                      edgecolors="black", linewidths=0.5, zorder=4)
    fig.colorbar(dots, ax=ax, label=f"pressure head (m), at least {MIN_PRESSURE:g}", shrink=0.8)

    lowest = np.argmin(pressure)
    ax.scatter(xs[lowest], ys[lowest], s=250, facecolors="none", edgecolors="red", linewidths=1.5, zorder=4)
    ax.annotate(f"lowest {pressure[lowest]:.2f} m", (xs[lowest], ys[lowest]), xytext=(0, -14),
                textcoords="offset points", ha="center", va="top", color="red")
    ax.set_title(f"{net.name}: cost {result.best.obj_value:,.0f} $")
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    budgets = {
        "two-loop": 20_000,
        "hanoi": 100_000,
    }
    for name, max_nfe in budgets.items():
        problem = make_problem(name)
        result = ypea.DE(max_nfe=max_nfe).solve(problem, seed=1)
        gap = 100 * (result.best.obj_value - problem.optimum) / problem.optimum
        print(f"{name}: cost {result.best.obj_value:,.0f} $, best known {problem.optimum:,} $, gap {gap:.2f}%")
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            fig = plot_network(problem, result)
            fig.savefig(out / f"water-network-{name}.png")
