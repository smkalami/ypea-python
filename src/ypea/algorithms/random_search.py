"""Random Search."""

from __future__ import annotations

from ..algorithm import Algorithm


class RandomSearch(Algorithm):
    """Pure random search: every iteration samples ``pop_size`` new points uniformly.

    A baseline for comparisons, for single and multi-objective problems. The result keeps
    the best solution found (or, with several objectives, the front).

    Parameters
    ----------
    pop_size : number of random points per iteration (default 100)
    max_archive : with several objectives, the largest size of ``Result.front``. None
        (default) keeps every non-dominated solution.
    """

    name = "Random Search"
    short_name = "RS"
    objectives = "both"

    def __init__(self, *, max_archive=None, **kwargs):
        self.max_archive = max_archive
        super().__init__(**kwargs)

    def initialize(self):
        self.pop = self.initial_population()

    def iterate(self):
        # exactly one draw per iteration, rng.random((pop_size, d))
        self.pop = self.random_population()
