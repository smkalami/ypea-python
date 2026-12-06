"""Supply chain network design: which warehouses to open, by cost and by CO2 emissions.

A company serves 40 customers from warehouses, and it can open a small or a large warehouse at
each of 12 candidate sites, or leave the site closed. Each customer is served by its nearest open
warehouse, and a warehouse cannot handle more than its capacity. Some sites run on green energy:
they emit less, but cost more to open. The two goals are the total cost (opening plus transport)
and the CO2 emissions (transport plus handling), so the answer is a front of trade-offs.

The instance is in data/ (drawn once from NumPy seed 7). With 3 choices at 12 sites there are 3^12 = 531 441
designs, few enough to check them all: the script finds the exact front by brute force and
compares the algorithms with it.

    python examples/applications/supply_chain.py         # solve with NSGA-III and check
    python examples/applications/supply_chain.py out     # also save a plot in out/
"""

import sys
from pathlib import Path

import numpy as np

import ypea

N_SITES = 12
N_CUSTOMERS = 40

# the instance
DATA = Path(__file__).parent / "data"
site_table = np.loadtxt(DATA / "supply_chain_sites.csv", delimiter=",", skiprows=1)  # x, y, green
customer_table = np.loadtxt(DATA / "supply_chain_customers.csv", delimiter=",", skiprows=1)  # x, y, demand
SITES = site_table[:, :2]  # positions in km
GREEN = site_table[:, 2] == 1  # sites with green energy
CUSTOMERS = customer_table[:, :2]
DEMAND = customer_table[:, 2]  # units per day

DISTANCE = np.linalg.norm(CUSTOMERS[:, None, :] - SITES[None, :, :], axis=2)  # (customers, sites)

# by size: 0 closed, 1 small, 2 large
OPENING_COST = np.array([0, 500, 900.0])  # per day
CAPACITY = np.array([0, 400, 1000.0])  # units per day
GREEN_PREMIUM = 1.5  # green sites cost 50 percent more to open
HANDLING_CO2 = np.where(GREEN, 0.05, 0.4)  # kg of CO2 per unit handled at each site
TRANSPORT_COST = 0.1  # per unit and km
TRANSPORT_CO2 = 0.002  # kg per unit and km


def cost_and_co2(size):
    """Cost, CO2 and capacity excess of a batch of designs: size has shape (n, N_SITES)."""
    n = len(size)
    is_open = size > 0
    # each customer goes to its nearest open site
    distance = np.where(is_open[:, None, :], DISTANCE[None, :, :], np.inf)  # (n, customers, sites)
    nearest = np.argmin(distance, axis=2)  # (n, customers)
    km = np.min(distance, axis=2)

    load = np.zeros((n, N_SITES))
    for site in range(N_SITES):
        load[:, site] = np.sum(DEMAND * (nearest == site), axis=1)

    premium = np.where(GREEN, GREEN_PREMIUM, 1.0)
    opening = np.sum(OPENING_COST[size] * premium, axis=1)
    transport = np.sum(km * DEMAND, axis=1)  # unit km

    cost = opening + TRANSPORT_COST * transport
    co2 = TRANSPORT_CO2 * transport + np.sum(load * HANDLING_CO2, axis=1)
    excess = np.max(load - CAPACITY[size], axis=1)  # <= 0 when every site has room

    no_site = ~is_open.any(axis=1)  # a design with every site closed serves nobody
    cost[no_site] = np.inf
    co2[no_site] = np.inf
    excess[no_site] = np.inf
    return cost, co2, excess


def design_objective(sol):
    cost, co2, excess = cost_and_co2(sol.size)
    return np.column_stack([cost, co2]), excess[:, None]


def make_problem():
    return ypea.Problem(
        ypea.Integer("size", shape=N_SITES, lb=0, ub=2),
        design_objective,
        n_obj=2,
        vectorized=True,
        name="supply chain",
    )


def exact_front():
    """The true front, by checking all 3^12 designs. Returns the (cost, CO2) of each front point."""
    designs = np.array(np.meshgrid(*[np.arange(3)] * N_SITES, indexing="ij")).reshape(N_SITES, -1).T
    values = []
    for chunk in np.array_split(designs, 100):
        cost, co2, excess = cost_and_co2(chunk)
        feasible = excess <= 0
        values.append(np.column_stack([cost[feasible], co2[feasible]]))
    values = np.vstack(values)

    # sort by cost, then keep each design that has less CO2 than every cheaper one
    order = np.lexsort((values[:, 1], values[:, 0]))
    front = [values[order[0]]]
    for i in order[1:]:
        if values[i, 1] < front[-1][1]:
            front.append(values[i])
    return np.array(front)


def points_found(front_values, true_front):
    """How many points of the true front a run found."""
    found = 0
    for point in true_front:
        if np.any(np.all(np.isclose(front_values, point), axis=1)):
            found += 1
    return found


def plot_front(result, true_front):
    import matplotlib.pyplot as plt

    values = result.front.obj_values
    found = points_found(values, true_front)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(true_front[:, 0], true_front[:, 1], "o", markersize=9, markerfacecolor="none", color="gray",
            label="exact front (all designs checked)")
    ax.plot(values[:, 0], values[:, 1], "o", markersize=3.5, color="tab:blue",
            label=f"{result.algorithm}: {found} of {len(true_front)} exact points found")

    cheapest = np.argmin(values[:, 0])
    cleanest = np.argmin(values[:, 1])
    ax.annotate(f"lowest cost, {values[cheapest, 1]:.0f} kg/day", values[cheapest], xytext=(10, 0),
                textcoords="offset points", va="center")
    ax.annotate(f"lowest CO2, {values[cleanest, 1]:.0f} kg/day", values[cleanest], xytext=(0, 30),
                textcoords="offset points", ha="right", va="bottom", arrowprops={"arrowstyle": "-", "color": "gray"})
    ax.set_xlabel("cost per day")
    ax.set_ylabel("CO2 per day (kg)")
    ax.legend()
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    problem = make_problem()
    result = ypea.NSGAIII(max_nfe=20_000, space="native").solve(problem, seed=1)
    print(result.summary())

    true_front = exact_front()
    print(f"exact front: {len(true_front)} designs, found {points_found(result.front.obj_values, true_front)}")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fig = plot_front(result, true_front)
        fig.savefig(out / "supply-chain.png")
