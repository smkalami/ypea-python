"""Antenna array design: thin a linear array to get the lowest side lobes.

A linear array has 100 elements, half a wavelength apart, symmetric about its center. Each
element is either on (fed with the same amplitude as the others) or off. The goal is the lowest
peak side lobe level (PSLL): the highest point of the pattern outside the main beam, in dB below
the main beam. The two edge elements stay on, so the array keeps its length and its beam width.
With symmetry there are 49 free on or off choices, so 2^49 (about 5.6e14) designs.

The full array, every element on, has a PSLL of -13.26 dB. The best published value for a
symmetric 100-element array is -21.33 dB (Goudos and Sahalos 2016, biogeography-based
optimization), which does not say whether the edge elements stay on.

    python examples/applications/antenna_array.py         # solve with ILS
    python examples/applications/antenna_array.py out     # also save a plot in out/
"""

import sys
from pathlib import Path

import numpy as np

import ypea

N_ELEMENTS = 100
HALF = N_ELEMENTS // 2  # elements on each side of the center
BEST_PUBLISHED = -21.33  # dB, Goudos and Sahalos (2016)

# u = sin(angle from broadside), from 0 to 1. The pattern is symmetric, so half of it is enough.
U = np.linspace(0, 1, 2001)


def pair_pattern(n_pairs, u):
    """The pattern of each pair of elements at the angles u: shape (angles, pairs).

    With a spacing of half a wavelength, pair n (n = 1 at the center) adds 2 cos(pi (n - 0.5) u).
    """
    return 2 * np.cos(np.pi * np.outer(u, np.arange(n_pairs) + 0.5))


PAIR_PATTERN = pair_pattern(HALF, U)


def array_factor(on, pattern=PAIR_PATTERN):
    """|AF(u)| of a batch of half arrays: on has shape (n, pairs), the center pair first."""
    return np.abs(on @ pattern.T)


def peak_side_lobe(on, pattern=PAIR_PATTERN):
    """Peak side lobe level in dB of a batch of half arrays, relative to the main beam."""
    af = array_factor(on, pattern)
    # the main beam ends at the first null: the first point where the pattern rises again
    rising = af[:, 1:] > af[:, :-1]
    first_null = np.argmax(rising, axis=1)
    outside = np.arange(af.shape[1])[None, :] > first_null[:, None]
    side_lobes = np.where(outside, af, 0)
    return 20 * np.log10(side_lobes.max(axis=1) / af[:, 0])


def with_edge(inner):
    """Add the edge element, always on, to the 49 free elements of each half array."""
    edge = np.ones((len(inner), 1), dtype=inner.dtype)
    return np.hstack([inner, edge])


def thinned_array(sol):
    return peak_side_lobe(with_edge(sol.on))


def make_problem():
    return ypea.Problem(
        ypea.Binary("on", shape=HALF - 1),
        thinned_array,
        vectorized=True,
        name="thinned array",
    )


def plot_pattern(result):
    """The pattern of the best array against the full array, and the elements that are on."""
    import matplotlib.pyplot as plt

    best = with_edge(result.best.solution.on[None, :])[0]
    full = np.ones(HALF)
    fig, (ax, strip) = plt.subplots(2, 1, figsize=(7, 4.8), height_ratios=[5, 1])

    designs = [
        (full, f"all {N_ELEMENTS} elements on", "gray", 0.8),
        (best, f"thinned, {2 * int(best.sum())} on", "tab:blue", 1.2),
    ]
    for on, label, color, width in designs:
        af = array_factor(on[None, :])[0]
        level = 20 * np.log10(np.maximum(af / af[0], 1e-4))
        peak = peak_side_lobe(on[None, :])[0]
        ax.plot(U, level, color=color, linewidth=width, label=f"{label}: peak side lobe {peak:.2f} dB")
        first_null = np.argmax(af[1:] > af[:-1])  # where the main beam ends, as in peak_side_lobe
        ax.hlines(peak, U[first_null], 1, color=color, linewidth=1, linestyle="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(-45, 2)
    ax.set_xlabel("u = sin(angle from broadside)")
    ax.set_ylabel("pattern (dB)")
    ax.legend(loc="upper right")

    elements = np.r_[best[::-1], best]  # the whole array, left edge to right edge
    colors = np.where(elements == 1, "tab:blue", "lightgray")
    strip.bar(np.arange(N_ELEMENTS), 1, width=1, color=colors)
    strip.axvline(N_ELEMENTS / 2 - 0.5, color="black", linewidth=1)  # the center of the array
    strip.set_xlim(-0.5, N_ELEMENTS - 0.5)
    strip.set_xticks([0, N_ELEMENTS // 4, 3 * N_ELEMENTS // 4, N_ELEMENTS - 1])
    strip.set_yticks([])
    strip.set_xlabel(f"element index ({int(elements.sum())} of {N_ELEMENTS} on)")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    problem = make_problem()
    result = ypea.ILS(max_nfe=200_000).solve(problem, seed=0)
    print(result.summary())

    best = with_edge(result.best.solution.on[None, :])[0]
    full = peak_side_lobe(np.ones((1, HALF)))[0]
    print(f"elements on: {2 * int(best.sum())} of {N_ELEMENTS}")
    print(f"full array: {full:.2f} dB, best published: {BEST_PUBLISHED} dB")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fig = plot_pattern(result)
        fig.savefig(out / "antenna-array.png")
