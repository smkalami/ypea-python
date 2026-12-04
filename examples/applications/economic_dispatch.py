"""Economic dispatch: share the demand among generators at the lowest fuel cost.

Two classic test systems:

- 6 units (Gaing 2003), demand 1263 MW, with transmission losses, ramp rate limits and
  prohibited operating zones. Best known cost 15449.90 $/h.
- 13 units with valve-point effects (Sinha, Chakrabarti and Chattopadhyay 2003), demand 1800 MW,
  no losses. The valve points make the cost curve wavy, with many local minima. Best known cost
  17963.83 $/h.

Data: Z.-L. Gaing, IEEE Trans. Power Systems 18(3), 2003, 1187 to 1195, with the loss constant
B00 = 0.0056 of the author's 2004 closure. N. Sinha, R. Chakrabarti and P. K. Chattopadhyay, IEEE
Trans. Evolutionary Computation 7(1), 2003, 83 to 93. The 6-unit data were checked against Gaing's
paper, and the 13-unit data as reprinted in open sources, both against published solutions.

    python examples/applications/economic_dispatch.py         # solve both systems
    python examples/applications/economic_dispatch.py out     # also save a plot in out/
"""

import sys
from pathlib import Path

import numpy as np

import ypea

# ---------------------------------------------------------------- 6 units with losses

DEMAND_6 = 1263.0  # MW

# cost of unit i: a[i] + b[i] P + c[i] P^2 in $/h, with P in MW
A_6 = np.array([240, 200, 220, 200, 220, 190.0])
B_6 = np.array([7.0, 10.0, 8.5, 11.0, 10.5, 12.0])
C_6 = np.array([0.0070, 0.0095, 0.0090, 0.0090, 0.0080, 0.0075])

P_MIN_6 = np.array([100, 50, 80, 50, 50, 50.0])
P_MAX_6 = np.array([500, 200, 300, 150, 200, 120.0])
P_PREVIOUS = np.array([440, 170, 200, 150, 190, 110.0])  # output in the previous hour
RAMP_UP = np.array([80, 50, 65, 50, 50, 50.0])  # MW per hour
RAMP_DOWN = np.array([120, 90, 100, 90, 90, 90.0])

# prohibited operating zones: two ranges per unit where it must not run
ZONES = [
    [(210, 240), (350, 380)],
    [(90, 110), (140, 160)],
    [(150, 170), (210, 240)],
    [(80, 90), (110, 120)],
    [(90, 110), (140, 150)],
    [(75, 85), (100, 105)],
]

# transmission loss coefficients (Kron's formula), per unit on a 100 MVA base
LOSS_B = np.array([
    [0.0017, 0.0012, 0.0007, -0.0001, -0.0005, -0.0002],
    [0.0012, 0.0014, 0.0009, 0.0001, -0.0006, -0.0001],
    [0.0007, 0.0009, 0.0031, 0.0000, -0.0010, -0.0006],
    [-0.0001, 0.0001, 0.0000, 0.0024, -0.0006, -0.0008],
    [-0.0005, -0.0006, -0.0010, -0.0006, 0.0129, -0.0002],
    [-0.0002, -0.0001, -0.0006, -0.0008, -0.0002, 0.0150],
])
LOSS_B0 = 1e-3 * np.array([-0.3908, -0.1297, 0.7047, 0.0591, 0.2161, -0.6635])
LOSS_B00 = 0.0056


def losses(power):
    """Transmission losses in MW."""
    p = power / 100  # per unit
    return 100 * (p @ LOSS_B @ p + LOSS_B0 @ p + LOSS_B00)


def dispatch_6(sol):
    power = sol.power
    cost = np.sum(A_6 + B_6 * power + C_6 * power**2)

    # inequalities (<= 0): how far a unit runs inside a prohibited zone
    inside = []
    for unit in range(6):
        for low, high in ZONES[unit]:
            inside.append(min(power[unit] - low, high - power[unit]))

    # equality (= 0): generation covers the demand and the losses
    balance = np.sum(power) - DEMAND_6 - losses(power)
    return cost, inside, [balance]


def make_problem_6():
    # the ramp rates narrow the limits for this hour
    lower = np.maximum(P_MIN_6, P_PREVIOUS - RAMP_DOWN)
    upper = np.minimum(P_MAX_6, P_PREVIOUS + RAMP_UP)
    return ypea.Problem(
        ypea.Real("power", lb=lower, ub=upper),
        dispatch_6,
        name="6 units",
        optimum=15449.90,
    )


# ---------------------------------------------------------------- 13 units with valve points

DEMAND_13 = 1800.0  # MW

# cost of unit i: a + b P + c P^2 + |e sin(f (P_min - P))| in $/h
A_13 = np.array([550, 309, 307, 240, 240, 240, 240, 240, 240, 126, 126, 126, 126.0])
B_13 = np.array([8.10, 8.10, 8.10, 7.74, 7.74, 7.74, 7.74, 7.74, 7.74, 8.60, 8.60, 8.60, 8.60])
C_13 = np.array([0.00028, 0.00056, 0.00056, 0.00324, 0.00324, 0.00324, 0.00324, 0.00324, 0.00324,
                 0.00284, 0.00284, 0.00284, 0.00284])
E_13 = np.array([300, 200, 200, 150, 150, 150, 150, 150, 150, 100, 100, 100, 100.0])
F_13 = np.array([0.035, 0.042, 0.042, 0.063, 0.063, 0.063, 0.063, 0.063, 0.063, 0.084, 0.084, 0.084, 0.084])
P_MIN_13 = np.array([0, 0, 0, 60, 60, 60, 60, 60, 60, 40, 40, 55, 55.0])
P_MAX_13 = np.array([680, 360, 360, 180, 180, 180, 180, 180, 180, 120, 120, 120, 120.0])


def cost_13(power):
    valve = np.abs(E_13 * np.sin(F_13 * (P_MIN_13 - power)))
    return np.sum(A_13 + B_13 * power + C_13 * power**2 + valve)


def dispatch_13(sol):
    # the optimizer sets units 1 to 12, and unit 13 takes the rest of the demand
    last = DEMAND_13 - np.sum(sol.power)
    power = np.append(sol.power, last)
    out_of_range = max(P_MIN_13[-1] - last, last - P_MAX_13[-1])  # <= 0 when unit 13 is within its limits
    return cost_13(power), [out_of_range]


def make_problem_13():
    return ypea.Problem(
        ypea.Real("power", lb=P_MIN_13[:-1], ub=P_MAX_13[:-1]),
        dispatch_13,
        name="13 units",
        optimum=17963.83,
    )


def plot_dispatch(result_6, result_13):
    """The output of each unit in the best solutions, against the range it may run in."""
    import matplotlib.pyplot as plt

    power_13 = np.append(result_13.best.solution.power, DEMAND_13 - np.sum(result_13.best.solution.power))
    # the ramp rates narrow the 6-unit limits for this hour, as in make_problem_6
    low_6 = np.maximum(P_MIN_6, P_PREVIOUS - RAMP_DOWN)
    high_6 = np.minimum(P_MAX_6, P_PREVIOUS + RAMP_UP)
    systems = [
        (f"6 units, {result_6.algorithm}", result_6.best.solution.power, low_6, high_6),
        (f"13 units, {result_13.algorithm}", power_13, P_MIN_13, P_MAX_13),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[6, 13], sharey=True)
    for ax, (name, power, low, high) in zip(axes, systems, strict=True):
        units = np.arange(1, len(power) + 1)
        ax.bar(units, high - low, bottom=low, width=0.4, color="lightgray", label="allowed range")
        ax.plot(units, power, "o", color="tab:blue", label="output", zorder=3)
        ax.set_xticks(units)
        ax.set_xlabel("unit")
        ax.set_title(name)

    # prohibited zones of the 6 units are gaps in their range
    for unit in range(6):
        for zone_low, zone_high in ZONES[unit]:
            axes[0].bar(unit + 1, zone_high - zone_low, bottom=zone_low, width=0.5, color="white")

    # valve points of the 13 units, where the wavy cost curve has a kink
    for unit in range(13):
        valve_points = np.arange(P_MIN_13[unit], P_MAX_13[unit], np.pi / F_13[unit])
        label = "valve point" if unit == 0 else None
        axes[1].plot(np.full(len(valve_points), unit + 1), valve_points, "_", color="black", markersize=8,
                     label=label)

    axes[0].set_ylabel("MW")
    axes[0].legend(loc="upper right")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None

    problem_6 = make_problem_6()
    result_6 = ypea.LSHADE(max_nfe=30_000).solve(problem_6, seed=1)
    print(result_6.summary())
    print("output (MW):", result_6.best.solution.power.round(2))
    print("losses (MW):", round(losses(result_6.best.solution.power), 4))
    print()

    problem_13 = make_problem_13()
    result_13 = ypea.DE(max_nfe=100_000).solve(problem_13, seed=1)
    print(result_13.summary())

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fig = plot_dispatch(result_6, result_13)
        fig.savefig(out / "dispatch.png")
