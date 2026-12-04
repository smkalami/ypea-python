"""Differential Evolution (DE)."""

from __future__ import annotations

import numpy as np

from ..algorithm import Algorithm, check, is_int, is_real

_BASES = {
    "rand": "rand", "best": "best",
    "current-to-best": "current-to-best", "target-to-best": "current-to-best",
    "rand-to-best": "rand-to-best",
}
_CROSSOVERS = {"bin": "bin", "binomial": "bin", "exp": "exp", "exponential": "exp"}


def parse_strategy(text):
    """Parse 'DE/base/k/crossover'. Missing parts default to 'DE/rand/1/bin'."""
    parts = [p for p in str(text).replace("\\", "/").replace(" ", "").lower().split("/") if p]
    if parts and parts[0] == "de":
        parts = parts[1:]
    base, k, cx = "rand", 1, "bin"
    for p in parts:
        if p.isdigit():
            k = int(p)
        elif p in _BASES:
            base = _BASES[p]
        elif p in _CROSSOVERS:
            cx = _CROSSOVERS[p]
        else:
            raise ValueError(f"unknown part {p!r} in DE strategy {text!r}")
    return base, k, cx


class DE(Algorithm):
    """Differential Evolution (Storn and Price, 1995 and 1997).

    Each trial vector mixes a mutant (a base vector plus F times the difference of random
    vectors) with its target, and replaces the target when it is at least as good. All
    trial vectors of an iteration are built from the same population.

    Parameters
    ----------
    strategy : str, optional
        Short form like ``"DE/best/2/bin"``. Sets ``base_vector``, ``diff_vectors_count``
        and ``crossover_method``.
    base_vector : "rand", "best", "current-to-best" or "rand-to-best".
        "target-to-best" is another name for "current-to-best". The pull toward the best
        vector uses the scale factor F.
    diff_vectors_count : number of difference vectors
    crossover_method : "bin" or "exp"
    crossover_prob : crossover rate CR (default 0.9). Price, Storn and Lampinen (2005,
        p. 166) advise 0.2 for separable functions and 0.9 or 0.95 when the variables
        depend on each other. 0.9 was chosen on benchmark tests.
    beta_min, beta_max : the scale factor is drawn uniformly from [beta_min, beta_max]
        for every component (jitter). The default is the fixed F = 0.5 of Storn and Price.
        For example, ``beta_min=0.2, beta_max=0.9`` draws F per component from [0.2, 0.9].
        The same book suggests F of 0.8 or more with CR 0.9, but that converges too slowly
        for short budgets, so raise F only for long runs.

    In exponential crossover, the number of copied components L is 1 to d with
    P(L >= v) = CR^(v - 1).

    References: R. Storn and K. Price, "Differential evolution: a simple and efficient
    heuristic for global optimization over continuous spaces", Journal of Global
    Optimization 11, 1997. K. V. Price, R. M. Storn and J. A. Lampinen, "Differential
    Evolution: A Practical Approach to Global Optimization", Springer, 2005.
    """

    name = "Differential Evolution"
    short_name = "DE"

    def __init__(self, strategy=None, *, base_vector="rand", diff_vectors_count=1,
                 crossover_method="bin", crossover_prob=0.9, beta_min=0.5, beta_max=0.5, **kwargs):
        if strategy is not None:
            parsed = parse_strategy(strategy)
            base = _BASES.get(base_vector, base_vector)
            given = (base, diff_vectors_count, _CROSSOVERS.get(crossover_method, crossover_method))
            for value, default, part in zip(given, ("rand", 1, "bin"), parsed, strict=True):
                if value != default and value != part:
                    raise ValueError(f"strategy {strategy!r} disagrees with {value!r}: give one or the other")
            base_vector, diff_vectors_count, crossover_method = parsed
        self.base_vector = _BASES.get(base_vector, base_vector)
        self.diff_vectors_count = diff_vectors_count
        self.crossover_method = _CROSSOVERS.get(crossover_method, crossover_method)
        self.crossover_prob = crossover_prob
        self.beta_min, self.beta_max = beta_min, beta_max
        super().__init__(**kwargs)

    @property
    def strategy(self):
        return f"DE/{self.base_vector}/{self.diff_vectors_count}/{self.crossover_method}"

    @strategy.setter
    def strategy(self, value):
        self.base_vector, self.diff_vectors_count, self.crossover_method = parse_strategy(value)

    def validate(self):
        super().validate()
        check(self.base_vector in _BASES.values(), f"unknown base_vector {self.base_vector!r}")
        check(self.crossover_method in ("bin", "exp"), "crossover_method must be 'bin' or 'exp'")
        check(is_int(self.diff_vectors_count, 1), "diff_vectors_count must be a positive integer")
        check(is_real(self.crossover_prob, 0, 1), "crossover_prob must be in [0, 1]")
        check(is_real(self.beta_min, 0) and is_real(self.beta_max, 0) and self.beta_min <= self.beta_max,
              "need 0 <= beta_min <= beta_max")
        need = 2 * self.diff_vectors_count + (self.base_vector in ("rand", "rand-to-best")) + 1
        check(self.pop_size >= need, f"{self.strategy} needs pop_size >= {need}")

    def initialize(self):
        self.pop = self.initial_population()

    def _beta(self, shape):
        return self.rng.uniform(self.beta_min, self.beta_max, shape)

    def iterate(self):
        X = self.pop.X
        n, d = X.shape
        k = self.diff_vectors_count
        uses_rand = self.base_vector in ("rand", "rand-to-best")
        # distinct random partners for every target, none equal to the target itself
        keys = self.rng.random((n, n))
        np.fill_diagonal(keys, np.inf)
        idx = np.argsort(keys, axis=1)[:, : 2 * k + uses_rand]

        best = self.best.X
        if self.base_vector == "rand":
            base = X[idx[:, 0]]
        elif self.base_vector == "best":
            base = np.broadcast_to(best, X.shape)
        elif self.base_vector == "current-to-best":
            base = X + self._beta(X.shape) * (best - X)
        else:  # rand-to-best
            r = X[idx[:, 0]]
            base = r + self._beta(X.shape) * (best - r)
        diffs = idx[:, int(uses_rand):]
        mutant = base.copy()
        for j in range(k):
            mutant += self._beta(X.shape) * (X[diffs[:, 2 * j]] - X[diffs[:, 2 * j + 1]])

        mask = self._crossover_mask(n, d)
        trial = np.where(mask, mutant, X)
        new = self.evaluate(trial)
        self.pop.replace(self.no_worse(new, self.pop), new)

    def _crossover_mask(self, n, d):
        cr = self.crossover_prob
        if self.crossover_method == "bin":
            mask = self.rng.random((n, d)) <= cr
            mask[np.arange(n), self.rng.integers(d, size=n)] = True
            return mask
        # exponential: from a random start, copy L consecutive components (cyclic), where
        # L is 1 plus the number of successes before the first failure, at most d
        start = self.rng.integers(d, size=n)
        if cr >= 1:
            length = np.full(n, d)
        else:
            length = np.minimum(self.rng.geometric(1 - cr, size=n), d)
        offset = (np.arange(d)[None, :] - start[:, None]) % d
        return offset < length[:, None]
