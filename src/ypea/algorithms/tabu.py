"""Tabu search."""

from __future__ import annotations

import numpy as np

from ..algorithm import check, is_int
from .local_search import LocalSearch


class TabuSearch(LocalSearch):
    """Tabu search with short-term memory (Glover 1989, Glover and Laguna 1997).

    Each iteration evaluates the candidate list (the whole neighborhood when it has at most
    ``candidate_size`` moves, otherwise a random sample of that size) and moves to the best
    candidate that is not tabu, even when it is worse than the current solution. A made
    move makes its attributes tabu for ``tenure`` iterations, so the search does not undo
    it: an item cannot go back to the position it left, a component cannot go back to its
    old value, and so on (see ``ypea.neighborhoods``). A tabu move is allowed when it gives
    a solution better than the best so far (``aspiration``). When every candidate is tabu,
    the one whose tabu status ends first is taken.

    Real variables use a fixed step (coordinate moves by default), so the search works at
    the resolution of ``step``.

    Parameters
    ----------
    tenure : how long a move stays tabu, in iterations: an int, a pair (low, high) for a
        tenure drawn at random each iteration (default (7, 20)), or "sqrt" for a random
        tenure between 0.5 sqrt(n) and 2 sqrt(n), where n is the number of elements (items
        or components). It is capped below the size of the neighborhood.
    tabu_rule : "either" (default, a move is tabu when any of its attributes is tabu, for
        example either swapped item going back) or "both" (all of them)
    inversion_attribute : for permutations, what an inversion makes tabu: "edges"
        (default, the two removed edges coming back, as for 2-opt on a tour) or
        "positions" (the end items going back)
    aspiration : allow a tabu move that beats the best so far (default True)
    step : the fixed Real step as a fraction of each range (default 0.01)
    candidate_size, moves, real_moves : as in ``HillClimbing`` (default 1000, all kinds,
        "coordinate")

    References: F. Glover, "Tabu search, Part I", ORSA Journal on Computing 1(3), 1989,
    190 to 206. F. Glover and M. Laguna, "Tabu Search", Kluwer, 1997.
    """

    name = "Tabu Search"
    short_name = "TS"

    def __init__(self, *, tenure=(7, 20), tabu_rule="either", inversion_attribute="edges", aspiration=True,
                 step=0.01, **kwargs):
        self.tenure = tenure
        self.tabu_rule = tabu_rule
        self.inversion_attribute = inversion_attribute
        self.aspiration = aspiration
        super().__init__(step=step, **kwargs)

    def validate(self):
        super().validate()
        t = self.tenure
        ok = (is_int(t, 1) or t == "sqrt"
              or (isinstance(t, (tuple, list)) and len(t) == 2 and all(is_int(v, 1) for v in t) and t[0] <= t[1]))
        check(ok, "tenure must be a positive int, a pair (low, high) of positive ints, or 'sqrt'")
        check(self.tabu_rule in ("either", "both"), "tabu_rule must be 'either' or 'both'")
        check(self.inversion_attribute in ("edges", "positions"), "inversion_attribute must be 'edges' or 'positions'")
        check(isinstance(self.aspiration, bool), "aspiration must be True or False")

    def _neighborhood_options(self):
        return {"inversion_attribute": self.inversion_attribute}

    def initialize(self):
        super().initialize()
        self.memory = {}  # attribute -> last iteration in which it is tabu
        t = self.tenure
        if t == "sqrt":
            n = sum(p.row_size * p.rows for p in self.nb.parts)
            t = (max(1, round(0.5 * np.sqrt(n))), max(1, round(2 * np.sqrt(n))))
        self._tenure = (t, t) if is_int(t) else tuple(t)

    def _draw_tenure(self, size):
        lo, hi = self._tenure
        t = lo if lo == hi else lo + int(self.rng.integers(hi - lo + 1))
        return int(min(t, max(size - 1, 1)))

    def iterate(self):
        if self.lost:  # a non-finite current solution tells nothing about its neighbors: start elsewhere
            self.restarts += 1
            self.pop = self.random_population(1)
            return
        values, moves, codes = self.candidates(self.pop)
        if not moves:  # nothing to move: start again elsewhere
            self.restarts += 1
            self.pop = self.random_population(1)
            return
        best = self.best.copy()  # the evaluation below updates the best
        trial = self.evaluate(codes)
        made, checked = self.nb.attributes(values, moves)
        until = np.array([self.memory.get(int(a), -1) for a in checked.ravel()]).reshape(checked.shape)
        has = checked >= 0
        active = has & (until >= self.iter)
        tabu = active.any(axis=1) if self.tabu_rule == "either" else has.any(axis=1) & (active | ~has).all(axis=1)
        if self.aspiration:
            tabu &= ~self.better(trial, best)
        order = self.argsort(trial)
        free = order[~tabu[order]]
        if len(free):
            i = int(free[0])
        else:  # all tabu: the one whose tabu status ends first
            ends = np.where(has, until, -1).max(axis=1) if self.tabu_rule == "either" else \
                np.where(active, until, np.iinfo(np.int64).max).min(axis=1)
            i = int(order[np.argmin(ends[order])])
        self.pop = trial[i]
        count = self.nb.count(values)
        t = self._draw_tenure(count if np.isfinite(count) else np.iinfo(np.int64).max)
        for a in made[i][made[i] >= 0]:
            self.memory[int(a)] = self.iter + t
