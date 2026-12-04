"""Portfolio selection with a cardinality constraint: return against risk.

An investor splits a budget among assets. A higher expected return comes with a higher risk
(the variance of the return, after Markowitz), so there is no single best portfolio, but a
front of best trade-offs. Real portfolios also hold a limited number of assets: here exactly 10
of the 31 assets of the Hang Seng data, each with at least 1 percent of the budget, as in Chang,
Meade, Beasley and Sharaiha (2000).

Data: OR-Library (J. E. Beasley, MIT license), files port1 and portef1, in ypea as
ypea.problems.port1(). The unconstrained efficient frontier (any number of assets) is the
reference: the front with 10 assets lies on it or slightly below it.

    python examples/applications/portfolio.py         # solve with NSGA-II
    python examples/applications/portfolio.py out     # also save a plot in out/
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

import ypea

N_ASSETS = 10  # assets in the portfolio
MIN_SHARE = 0.01  # smallest share of the budget for a held asset


def weights(share):
    """Turn free shares in [0, 1] into weights that sum to 1, each at least MIN_SHARE."""
    share = np.where(np.sum(share, axis=1, keepdims=True) > 0, share, 1.0)  # all zero: equal shares
    total = np.sum(share, axis=1, keepdims=True)
    return MIN_SHARE + (1 - N_ASSETS * MIN_SHARE) * share / total


def risk_and_return(sol, mean, cov):
    """For a batch of portfolios: the variance (minimized) and the negative mean return
    (minimized, so the return is maximized)."""
    held = sol.assets  # (n, N_ASSETS) indices of the held assets
    w = weights(sol.share)  # (n, N_ASSETS)
    expected = np.sum(w * mean[held], axis=1)
    held_cov = cov[held[:, :, None], held[:, None, :]]  # (n, N_ASSETS, N_ASSETS)
    variance = np.einsum("ni,nij,nj->n", w, held_cov, w)
    return np.column_stack([variance, -expected])


def make_problem():
    mean, cov, frontier = ypea.problems.port1()
    objective = partial(risk_and_return, mean=mean, cov=cov)
    reference = np.column_stack([frontier[:, 1], -frontier[:, 0]])  # (variance, -return)
    return ypea.Problem(
        [
            ypea.Selection("assets", n=len(mean), k=N_ASSETS),
            ypea.Real("share", shape=N_ASSETS, lb=0, ub=1),
        ],
        objective,
        n_obj=2,
        vectorized=True,
        name="port1",
        info={"pareto_front": reference},  # for experiments: the unconstrained frontier as the reference
    )


def front_igd(front_values):
    """IGD of a front against the unconstrained frontier, with both objectives scaled to [0, 1]
    by the range of the frontier. Lower is better, 0 would lie exactly on it."""
    _, _, frontier = ypea.problems.port1()
    reference = np.column_stack([frontier[:, 1], -frontier[:, 0]])  # (variance, -return)
    low = reference.min(axis=0)
    high = reference.max(axis=0)
    return ypea.indicators.igd((front_values - low) / (high - low), (reference - low) / (high - low))


def plot_front(result):
    import matplotlib.pyplot as plt

    _, _, frontier = ypea.problems.port1()
    values = result.front.obj_values
    risk = values[:, 0]
    mean_return = -100 * values[:, 1]  # in percent
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(frontier[:, 1], 100 * frontier[:, 0], color="gray", linewidth=1.5, label="unconstrained frontier")
    ax.scatter(risk, mean_return, s=4, color="tab:blue", label=f"{N_ASSETS} assets, {result.algorithm}",
               rasterized=True)
    top = np.argmax(mean_return)
    ax.annotate(f"highest return found\nwith {N_ASSETS} assets", (risk[top], mean_return[top]), xytext=(0, -30),
                textcoords="offset points", ha="center", va="top", arrowprops={"arrowstyle": "-", "color": "gray"})
    ax.set_xlabel("risk (variance of the weekly return)")
    ax.set_ylabel("mean weekly return (%)")
    ax.legend()
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    problem = make_problem()
    result = ypea.NSGAII(max_nfe=100_000).solve(problem, seed=1)
    print(result.summary())
    print("IGD against the unconstrained frontier:", round(front_igd(result.front.obj_values), 4))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fig = plot_front(result)
        fig.savefig(out / "portfolio.png")
