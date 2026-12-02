"""Small real data sets for examples."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_DATA = Path(__file__).parent / "data"


def port1():
    """The Hang Seng portfolio data of OR-Library (port1): 31 assets.

    Returns ``(mean, cov, frontier)``: the mean weekly return of each asset (31,), the
    covariance matrix of the returns (31, 31), and 2000 points of the unconstrained efficient
    frontier as (return, variance) pairs (2000, 2), from the file portef1.

    T.-J. Chang, N. Meade, J. E. Beasley and Y. M. Sharaiha, "Heuristics for cardinality
    constrained portfolio optimisation", Computers and Operations Research 27, 2000, 1271 to
    1302. Data from OR-Library (J. E. Beasley, MIT license).
    """
    path = _DATA / "port1.txt"
    with open(path) as f:
        n = int(f.readline())
    values = np.loadtxt(path, skiprows=1, max_rows=n)
    mean = values[:, 0]
    std = values[:, 1]

    correlation = np.zeros((n, n))
    pairs = np.loadtxt(path, skiprows=n + 1)
    for i, j, value in pairs:
        correlation[int(i) - 1, int(j) - 1] = value
        correlation[int(j) - 1, int(i) - 1] = value
    cov = correlation * np.outer(std, std)

    frontier = np.loadtxt(_DATA / "portef1.txt")
    return mean, cov, frontier

