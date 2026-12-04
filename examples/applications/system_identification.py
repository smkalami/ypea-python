"""System identification with structure selection: which terms does the model need?

A nonlinear dynamic system is driven by a slowly changing random input u, and random noise
enters its dynamics at each step. The model is a sum of candidate terms (past outputs and inputs, their
products and squares), and the search chooses which terms it has. The coefficients of each
choice come from ordinary least squares, and the score is the Bayesian information criterion
(BIC), which rewards a good fit and charges for every extra term.

The data are simulated from a seed with a known true model of five terms (see true_system):

    y(t) = 0.7 y(t-1) + u(t-1) - u(t-2) + 0.3 y(t-1) u(t-1) - 0.2 y(t-2)^2 + noise

With lags up to 2 there are 15 candidate terms and 2^15 = 32 768 structures, few enough to check
them all. With lags up to 3 there are 28 terms and 2^28 (about 268 million) structures.

    python examples/applications/system_identification.py         # solve and check
    python examples/applications/system_identification.py out     # also save a plot in out/
"""

import itertools
import sys
from functools import partial
from pathlib import Path

import numpy as np

import ypea

N_ESTIMATION = 500  # samples to fit the model
N_VALIDATION = 300  # new samples to test it
NOISE = 0.05

TRUE_TERMS = ["y(t-1)", "u(t-1)", "u(t-2)", "y(t-1)*u(t-1)", "y(t-2)^2"]


def true_system(u, noise):
    """The system that makes the data. The search does not know it."""
    y = np.zeros(len(u))
    for t in range(2, len(u)):
        y[t] = 0.7 * y[t - 1] + u[t - 1] - u[t - 2] + 0.3 * y[t - 1] * u[t - 1] - 0.2 * y[t - 2] ** 2 + noise[t]
    return y


def slow_input(rng, n):
    """A random input that changes slowly: each step keeps 98 percent of the last value."""
    u = np.zeros(n + 200)
    for t in range(1, n + 200):
        u[t] = 0.98 * u[t - 1] + 0.1 * rng.standard_normal()
    return u[200:]  # drop the start, so the input does not begin at 0


def candidate_terms(y, u, max_lag):
    """Names and values of all candidate terms at each time t >= max_lag.

    The terms are a constant, the lagged outputs and inputs, and all their products and squares.
    Returns the names, a (samples, terms) matrix and the outputs y(t) they should explain.
    """
    n = len(y)
    signals = {}
    for lag in range(1, max_lag + 1):
        signals[f"y(t-{lag})"] = y[max_lag - lag:n - lag]
    for lag in range(1, max_lag + 1):
        signals[f"u(t-{lag})"] = u[max_lag - lag:n - lag]

    names = ["1"]
    columns = [np.ones(n - max_lag)]
    for name, values in signals.items():
        names.append(name)
        columns.append(values)
    keys = list(signals)
    for i in range(len(keys)):
        for j in range(i, len(keys)):
            if i == j:
                names.append(f"{keys[i]}^2")
            else:
                names.append(f"{keys[i]}*{keys[j]}")
            columns.append(signals[keys[i]] * signals[keys[j]])
    return names, np.column_stack(columns), y[max_lag:]


def simulate(terms, coefficients, u, max_lag):
    """Run a model (a mask of candidate terms) over the input u, feeding back its own past outputs."""
    y = np.zeros(len(u))
    for t in range(max_lag, len(u)):
        row = candidate_terms(y[t - max_lag:t + 1], u[t - max_lag:t + 1], max_lag)[1]
        y[t] = row[0, terms] @ coefficients
    return y


# the data, generated from a seed: estimation first, then validation
rng = np.random.default_rng(21)
U_ESTIMATION = slow_input(rng, N_ESTIMATION)
Y_ESTIMATION = true_system(U_ESTIMATION, NOISE * rng.standard_normal(N_ESTIMATION))
U_VALIDATION = slow_input(rng, N_VALIDATION)
Y_VALIDATION = true_system(U_VALIDATION, NOISE * rng.standard_normal(N_VALIDATION))


def fit(terms, regressors, target):
    """Least squares coefficients of the chosen terms (a boolean mask)."""
    return np.linalg.lstsq(regressors[:, terms], target, rcond=None)[0]


def bic(terms, regressors, target):
    """Bayesian information criterion of a structure: lower is better."""
    n = len(target)
    k = np.sum(terms)
    if k == 0:
        residual = target
    else:
        residual = target - regressors[:, terms] @ fit(terms, regressors, target)
    rss = residual @ residual
    return n * np.log(rss / n) + k * np.log(n)


def model_score(sol, regressors, target):
    return bic(sol.terms == 1, regressors, target)


def make_problem(max_lag):
    names, regressors, target = candidate_terms(Y_ESTIMATION, U_ESTIMATION, max_lag)
    objective = partial(model_score, regressors=regressors, target=target)
    return ypea.Problem(
        ypea.Binary("terms", shape=len(names)),
        objective,
        name=f"{len(names)} candidates",
    )


def exact_best(max_lag=2):
    """The best structure by checking every one (2^15 for max_lag 2). Returns the mask and its BIC.

    All structures with the same number of terms are fitted at once, through the normal equations
    (regressors' regressors) coef = regressors' target, which give the same fit as least squares.
    """
    names, regressors, target = candidate_terms(Y_ESTIMATION, U_ESTIMATION, max_lag)
    m = len(names)
    n = len(target)
    gram = regressors.T @ regressors
    projection = regressors.T @ target
    best_terms, best_value = np.zeros(m, dtype=bool), bic(np.zeros(m, dtype=bool), regressors, target)
    for k in range(1, m + 1):
        chosen = np.array(list(itertools.combinations(range(m), k)))  # (structures, k) term indices
        a = gram[chosen[:, :, None], chosen[:, None, :]]
        b = projection[chosen]
        coefficients = np.linalg.solve(a, b[:, :, None])[:, :, 0]
        rss = target @ target - np.sum(b * coefficients, axis=1)
        values = n * np.log(rss / n) + k * np.log(n)
        i = np.argmin(values)
        if values[i] < best_value:
            best_terms = np.zeros(m, dtype=bool)
            best_terms[chosen[i]] = True
            best_value = values[i]
    return best_terms, bic(best_terms, regressors, target)


def forward_selection(max_lag):
    """Classic forward selection: add the term that helps most, one at a time, until every term is in.

    Returns the structure with the lowest BIC along the way. Stopping at the first step that does
    not help would never do better.
    """
    names, regressors, target = candidate_terms(Y_ESTIMATION, U_ESTIMATION, max_lag)
    terms = np.zeros(len(names), dtype=bool)
    best_terms, best_value = terms.copy(), bic(terms, regressors, target)
    while not terms.all():
        step_term, step_value = None, np.inf
        for j in np.flatnonzero(~terms):
            terms[j] = True
            trial = bic(terms, regressors, target)
            terms[j] = False
            if trial < step_value:
                step_term, step_value = j, trial
        terms[step_term] = True
        if step_value < best_value:
            best_terms, best_value = terms.copy(), step_value
    return best_terms, best_value


def stepwise_selection(max_lag):
    """Classic stepwise selection from the full model: add or drop the one term that helps most,
    until no single change helps."""
    names, regressors, target = candidate_terms(Y_ESTIMATION, U_ESTIMATION, max_lag)
    terms = np.ones(len(names), dtype=bool)
    value = bic(terms, regressors, target)
    while True:
        best_term, best_value = None, value
        for j in range(len(names)):
            terms[j] = not terms[j]
            trial = bic(terms, regressors, target)
            terms[j] = not terms[j]
            if trial < best_value:
                best_term, best_value = j, trial
        if best_term is None:
            return terms, value
        terms[best_term] = not terms[best_term]
        value = best_value


def term_names(terms, max_lag):
    names = candidate_terms(Y_ESTIMATION, U_ESTIMATION, max_lag)[0]
    chosen = []
    for j in np.flatnonzero(terms):
        chosen.append(names[j])
    return chosen


def free_run(terms, max_lag):
    """Fit the structure on the estimation data and simulate it on the validation input."""
    names, regressors, target = candidate_terms(Y_ESTIMATION, U_ESTIMATION, max_lag)
    coefficients = fit(terms, regressors, target)
    return simulate(terms, coefficients, U_VALIDATION, max_lag)


def plot_validation(result, max_lag):
    """Free-run prediction of the best structure on the validation data."""
    import matplotlib.pyplot as plt

    best = result.best.solution.terms == 1
    t = np.arange(N_VALIDATION)

    fig, (ax_u, ax_y) = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True, height_ratios=[1, 2.2])
    ax_u.plot(t, U_VALIDATION, color="gray")
    ax_u.set_ylabel("input u")
    prediction = free_run(best, max_lag)
    rms = np.sqrt(np.mean((prediction - Y_VALIDATION) ** 2))
    ax_y.plot(t, Y_VALIDATION, color="black", linewidth=1.8, alpha=0.35, label="measured output")
    ax_y.plot(t, prediction, color="tab:blue", linewidth=1.2, label=f"model selected by {result.algorithm}")
    ax_y.set_title(f"Free-run prediction on {N_VALIDATION} validation samples, RMS error {rms:.3f}")
    ax_y.set_xlabel("time step (validation data)")
    ax_y.set_ylabel("output y")
    ax_y.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    budgets = {
        2: 1_000,
        3: 3_000,
    }
    for max_lag, max_nfe in budgets.items():
        problem = make_problem(max_lag)
        result = ypea.GA(max_nfe=max_nfe, space="native").solve(problem, seed=1)
        terms = result.best.solution.terms == 1
        print(f"{problem.name}: GA BIC {result.best.obj_value:.2f}, terms {term_names(terms, max_lag)}")
        terms, value = forward_selection(max_lag)
        print(f"  forward selection BIC {value:.2f}, terms {term_names(terms, max_lag)}")
        terms, value = stepwise_selection(max_lag)
        print(f"  stepwise selection BIC {value:.2f}, terms {term_names(terms, max_lag)}")
        if max_lag == 2:
            terms, value = exact_best()
            print(f"  exact best BIC {value:.2f}, terms {term_names(terms, max_lag)}")
        if out is not None and max_lag == 2:
            out.mkdir(parents=True, exist_ok=True)
            fig = plot_validation(result, max_lag)
            fig.savefig(out / "system-identification.png")
