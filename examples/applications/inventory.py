"""Inventory control by simulation: the (s, S) policies of one warehouse and four retailers.

A warehouse buys from a supplier and supplies four shops (retailers). Every day each location
checks its inventory position (stock on hand plus stock on the way). When it is at or below its
reorder point s, it orders up to its level S. Customers who find a shop empty buy elsewhere: their
sales are lost. When the warehouse cannot fill all shop orders, it shares its stock in proportion
to the orders. The cost per day is holding, ordering and lost sales, averaged over a simulation of
random (Poisson) demand.

The variables are s and the order size Q = S - s at each of the five locations. The objective
is the mean cost over fixed demand scenarios (common random numbers), so it is deterministic.
The scenarios are in data/: Poisson draws with the means below, from NumPy seeds 2026 (for the
search) and 99 (300 new scenarios to check the result).

    python examples/applications/inventory.py         # solve with CMA-ES and check out of sample
    python examples/applications/inventory.py out     # also save a plot in out/
"""

import sys
from pathlib import Path

import numpy as np

import ypea

DATA = Path(__file__).parent / "data"

N_RETAILERS = 4
MEAN_DEMAND = np.array([4.0, 6.0, 8.0, 10.0])  # customers per day at each shop
WAREHOUSE_LEAD_TIME = 5  # days from the supplier to the warehouse
RETAILER_LEAD_TIME = 2  # days from the warehouse to a shop

WAREHOUSE_HOLDING = 1.0  # per unit and day, the same everywhere: the money tied up in stock
RETAILER_HOLDING = 1.0
WAREHOUSE_ORDER_COST = 100.0  # fixed cost per order
RETAILER_ORDER_COST = 20.0
LOST_SALE_COST = 20.0  # per unit of demand not met

WARM_UP = 30  # days simulated before costs count
DAYS = 100  # days with costs
SCENARIOS = 60  # demand scenarios

# bounds of s and Q: the warehouse first, then the four shops
S_UPPER = np.array([400, 80, 80, 80, 80])
Q_UPPER = np.array([400, 100, 100, 100, 100])


def read_demand(name):
    """Daily demand at each shop from a data file: shape (scenarios, days, shops)."""
    table = np.loadtxt(DATA / name, delimiter=",", skiprows=1)  # scenario, day, shop1 to shop4
    return table[:, 2:].reshape(-1, WARM_UP + DAYS, N_RETAILERS)


DEMAND = read_demand("inventory_demand.csv")  # common random numbers: the same demand for every policy


def simulate(s, q, demand=DEMAND, by_location=False):
    """Mean cost per day of a batch of policies. s and q have shape (n, 5), warehouse first.

    Returns shape (n,), or (n, 5) with the cost of each location when by_location is True.
    """
    n = len(s)
    scenarios = len(demand)
    s = s.astype(float)[:, None, :]  # (n, 1, 5), broadcast over scenarios
    big_s = s + q[:, None, :]

    # stock on hand at the start: the order up to level S
    warehouse = np.broadcast_to(big_s[:, :, 0], (n, scenarios)).copy()
    shops = np.broadcast_to(big_s[:, :, 1:], (n, scenarios, N_RETAILERS)).copy()
    # stock on the way, as ring buffers indexed by day % lead time
    warehouse_pipe = np.zeros((WAREHOUSE_LEAD_TIME, n, scenarios))
    shop_pipe = np.zeros((RETAILER_LEAD_TIME, n, scenarios, N_RETAILERS))

    cost = np.zeros((n, scenarios, 1 + N_RETAILERS))
    for day in range(WARM_UP + DAYS):
        # deliveries arrive
        w = day % WAREHOUSE_LEAD_TIME
        r = day % RETAILER_LEAD_TIME
        warehouse += warehouse_pipe[w]
        warehouse_pipe[w] = 0
        shops += shop_pipe[r]
        shop_pipe[r] = 0

        # customers buy what is on the shelf, the rest is lost
        sold = np.minimum(shops, demand[:, day, :])
        lost = demand[:, day, :] - sold
        shops -= sold

        # shops order up to S when their position is at or below s
        position = shops + shop_pipe.sum(axis=0)
        wanted = np.where(position <= s[:, :, 1:], big_s[:, :, 1:] - position, 0.0)
        total = wanted.sum(axis=2)
        share = np.minimum(1.0, warehouse / np.maximum(total, 1.0))  # rationing when short
        shipped = np.floor(wanted * share[:, :, None])
        warehouse -= shipped.sum(axis=2)
        shop_pipe[r] = shipped  # arrives in RETAILER_LEAD_TIME days

        # the warehouse orders from the supplier in the same way
        position = warehouse + warehouse_pipe.sum(axis=0)
        ordered = np.where(position <= s[:, :, 0], big_s[:, :, 0] - position, 0.0)
        warehouse_pipe[w] = ordered

        if day >= WARM_UP:
            cost[:, :, 0] += WAREHOUSE_HOLDING * warehouse + WAREHOUSE_ORDER_COST * (ordered > 0)
            cost[:, :, 1:] += RETAILER_HOLDING * shops + RETAILER_ORDER_COST * (shipped > 0) + LOST_SALE_COST * lost

    per_location = cost.mean(axis=1) / DAYS
    if by_location:
        return per_location
    return per_location.sum(axis=1)


def policy_cost(sol):
    return simulate(sol.s, sol.q)


def make_problem():
    return ypea.Problem(
        [
            ypea.Integer("s", lb=0, ub=S_UPPER),
            ypea.Integer("q", lb=1, ub=Q_UPPER),
        ],
        policy_cost,
        vectorized=True,
        name="inventory",
    )


# each location tuned alone: a full grid search of (s, Q) for each shop as if the warehouse never ran
# short, then the warehouse tuned for those shops
TUNED_ALONE_S = np.array([105, 9, 13, 17, 21])
TUNED_ALONE_Q = np.array([53, 11, 14, 14, 17])


def plot_costs(s, q, label):
    """Cost per day of each location, for the policy (s, q) and for the locations tuned alone."""
    import matplotlib.pyplot as plt

    alone = simulate(TUNED_ALONE_S[None], TUNED_ALONE_Q[None], by_location=True)[0]
    found = simulate(s[None], q[None], by_location=True)[0]
    names = ["warehouse", "shop 1", "shop 2", "shop 3", "shop 4"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(x - 0.2, alone, 0.4, color="gray", label=f"tuned separately ({alone.sum():.1f} per day)")
    ax.bar_label(bars, fmt="%.1f", fontsize=8)
    bars = ax.bar(x + 0.2, found, 0.4, color="tab:blue",
                  label=f"tuned jointly with {label} ({found.sum():.1f} per day)")
    ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylabel("cost per day")
    ax.set_title(f"Joint tuning saves {alone.sum() - found.sum():.1f} per day on the {SCENARIOS} tuning scenarios")
    ax.legend()
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    problem = make_problem()
    result = ypea.CMAES(pop_size=50, max_nfe=10_000).solve(problem, seed=1)
    print(result.summary())

    best = result.best.solution
    fresh = read_demand("inventory_fresh.csv")  # demand the search has never seen
    alone = simulate(TUNED_ALONE_S[None], TUNED_ALONE_Q[None], demand=fresh)[0]
    found = simulate(best.s[None], best.q[None], demand=fresh)[0]
    print(f"s = {best.s}, Q = {best.q}")
    print(f"out of sample: each tuned alone {alone:.2f}, CMA-ES {found:.2f} per day")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fig = plot_costs(best.s, best.q, "CMA-ES")
        fig.savefig(out / "inventory.png")
