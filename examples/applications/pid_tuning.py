"""PID controller tuning: the best gains for a step change of the set point.

A PID controller drives a plant (here three equal first order lags, 1 / (s + 1)^3) to a set
point. Its control signal is u = Kp e + Ki (integral of e) - Kd dy/dt, where e is the error
between the set point and the output. The goal is the smallest ITAE (integral of time times
absolute error) after a unit step of the set point, with at most 5 percent overshoot and a
control signal within +-10 (the actuator's range).

The classic Ziegler and Nichols rule gives Kp = 4.8, Ki = 2.65 and Kd = 2.18 for this plant,
with an ITAE of 5.54 and 54 percent overshoot.

    python examples/applications/pid_tuning.py         # tune with L-SHADE
    python examples/applications/pid_tuning.py out     # also save a plot in out/
"""

import sys
from pathlib import Path

import numpy as np

import ypea

DT = 0.01  # simulation time step (s)
TIMES = np.arange(0, 20 + DT, DT)

# the plant 1 / (s + 1)^3 as x' = A x + B u, with output y = x3
A = np.array([
    [-1.0, 0.0, 0.0],
    [1.0, -1.0, 0.0],
    [0.0, 1.0, -1.0],
])
B = np.array([1.0, 0.0, 0.0])

MAX_OVERSHOOT = 0.05
MAX_CONTROL = 10.0

# Ziegler and Nichols: ultimate gain 8 and period 2 pi / sqrt(3) for this plant
ULTIMATE_PERIOD = 2 * np.pi / np.sqrt(3)
ZIEGLER_NICHOLS = np.array([4.8, 4.8 / (ULTIMATE_PERIOD / 2), 4.8 * ULTIMATE_PERIOD / 8])


def simulate(kp, ki, kd):
    """Step responses of a batch of PID controllers, one row per controller.

    Returns the outputs y (n, len(TIMES)) and the control signals u (n, len(TIMES)).
    """
    n = len(kp)
    x = np.zeros((n, 3))  # plant states
    integral = np.zeros(n)
    outputs = np.zeros((n, len(TIMES)))
    controls = np.zeros((n, len(TIMES)))
    for k in range(len(TIMES)):
        y = x[:, 2]
        error = 1.0 - y  # the set point is 1
        slope = x[:, 1] - x[:, 2]  # dy/dt of this plant
        u = kp * error + ki * integral - kd * slope  # derivative on the output, no kick at the step
        outputs[:, k] = y
        controls[:, k] = u
        integral = integral + error * DT
        x = x + DT * (x @ A.T + u[:, None] * B)
    return outputs, controls


def tuning_objective(sol):
    kp = sol.gains[:, 0]
    ki = sol.gains[:, 1]
    kd = sol.gains[:, 2]
    with np.errstate(all="ignore"):  # unstable gains may overflow: their value is then infinite
        y, u = simulate(kp, ki, kd)
        itae = np.sum(TIMES * np.abs(1.0 - y), axis=1) * DT
        overshoot = np.max(y, axis=1) - 1.0
        largest_control = np.max(np.abs(u), axis=1)
    limits = np.column_stack([
        overshoot - MAX_OVERSHOOT,
        largest_control - MAX_CONTROL,
    ])
    return itae, limits


def make_problem():
    return ypea.Problem(
        ypea.Real("gains", shape=3, lb=0, ub=20),
        tuning_objective,
        vectorized=True,
        name="PID",
    )


def plot_responses(result):
    """Step responses and control signals of the tuned and the Ziegler and Nichols controllers."""
    import matplotlib.pyplot as plt

    gains = np.vstack([result.best.solution.gains, ZIEGLER_NICHOLS])
    y, u = simulate(gains[:, 0], gains[:, 1], gains[:, 2])
    labels = ["tuned", "Ziegler and Nichols"]
    styles = ["-", "--"]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    for i in range(2):
        top.plot(TIMES, y[i], styles[i], label=labels[i])
        bottom.plot(TIMES, u[i], styles[i], label=labels[i])

    limit = 1.0 + MAX_OVERSHOOT
    top.axhline(1.0, color="gray", linestyle=":")
    top.axhline(limit, color="red", linestyle=":", linewidth=1)
    top.text(TIMES[-1], 1.0, "set point 1 ", ha="right", va="top", color="gray")
    top.text(TIMES[-1], limit, f"overshoot limit {limit:g} ", ha="right", va="bottom", color="red")
    peak = np.argmax(y[1])
    top.annotate(f"{100 * (y[1, peak] - 1):.0f}% overshoot", (TIMES[peak], y[1, peak]), xytext=(20, 0),
                 textcoords="offset points", va="center")

    bottom.axhline(MAX_CONTROL, color="red", linestyle=":", linewidth=1)
    bottom.text(TIMES[-1], MAX_CONTROL, f"control limit |u| ≤ {MAX_CONTROL:g} ",
                ha="right", va="top", color="red")
    top.set_ylabel("output y")
    bottom.set_ylabel("control u")
    bottom.set_xlabel("time (s)")
    top.legend()
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    problem = make_problem()
    result = ypea.LSHADE(max_nfe=3_000).solve(problem, seed=1)
    print(result.summary())
    print("gains Kp, Ki, Kd:", result.best.solution.gains.round(3))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fig = plot_responses(result)
        fig.savefig(out / "pid.png")
