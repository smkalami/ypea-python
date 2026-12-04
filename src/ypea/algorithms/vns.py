"""Variable neighborhood search."""

from __future__ import annotations

from ..algorithm import check, is_int, is_real
from .local_search import LocalSearch


class VNS(LocalSearch):
    """Variable neighborhood search (Mladenović and Hansen 1997, Hansen and Mladenović 2003).

    Each iteration shakes the current solution with k random moves of the basic move kind
    (the first kind of each variable) and improves the result with a local search. If the
    result is better, it becomes the current solution and k goes back to 1. Otherwise k
    grows by 1, and after ``k_max`` it starts again at 1. With ``shaking="distinct"`` the k
    moves change different elements (items, positions or components), so the shaken
    solution is k moves away.

    Variants:

    - "basic" (default): the local search is hill climbing over all move kinds.
    - "general": the local search is variable neighborhood descent (VND). It tries the
      move kinds in order (``moves`` sets the order, the default for permutations is swap,
      insertion, inversion) and goes back to the first kind after every improvement.
    - "reduced": no local search, only shaking.

    The local search runs to a local optimum, with first or best improvement
    (``improvement``). With Real variables it then halves the step, down to ``step_min``.

    Parameters
    ----------
    variant : "basic" (default), "general" or "reduced"
    k_max : largest number of shaking moves: an int (default 5) or "size" (the number of
        elements, items or components)
    shaking : "distinct" (default) or "random" (k moves that may repeat elements)
    improvement : "first" (default) or "best" improvement in the local search
    batch : neighbors evaluated together with first improvement (default 10, see ``HillClimbing``)
    candidate_size, moves, real_moves, step, step_min : as in ``HillClimbing`` (default
        1000, all kinds, "coordinate", 0.1, 1e-8)

    References: N. Mladenović and P. Hansen, "Variable neighborhood search", Computers and
    Operations Research 24(11), 1997, 1097 to 1100. P. Hansen and N. Mladenović, "Variable
    neighborhood search", in Handbook of Metaheuristics, 2003, 145 to 184. P. Hansen and
    N. Mladenović, "Variable neighborhood search: principles and applications", European
    Journal of Operational Research 130, 2001, 449 to 467.
    """

    name = "Variable Neighborhood Search"
    short_name = "VNS"
    renamed = {"strategy": ("improvement", None)}

    def __init__(self, *, variant="basic", k_max=5, shaking="distinct", improvement="first", batch=10,
                 step_min=1e-8, **kwargs):
        self.variant = variant
        self.k_max = k_max
        self.shaking = shaking
        self.improvement = improvement
        self.batch = batch
        self.step_min = step_min
        super().__init__(**kwargs)

    def validate(self):
        super().validate()
        check(self.variant in ("basic", "general", "reduced"), "variant must be 'basic', 'general' or 'reduced'")
        check(is_int(self.k_max, 1) or self.k_max == "size", "k_max must be a positive int or 'size'")
        check(self.shaking in ("distinct", "random"), "shaking must be 'distinct' or 'random'")
        check(self.improvement in ("first", "best"), "improvement must be 'first' or 'best'")
        check(is_int(self.batch, 1), "batch must be a positive integer")
        check(is_real(self.step_min, 0) and 0 < self.step_min <= self.step, "step_min must be in (0, step]")

    def initialize(self):
        super().initialize()
        self.k = 1
        self._k_max = self.k_max if self.k_max != "size" else max(1, sum(p.row_size * p.rows for p in self.nb.parts))
        if self.variant != "reduced":
            self.pop = self._descend(self.pop)

    def _descend(self, pop):
        levels = [None] if self.variant == "basic" else list(range(self.nb.levels))
        return self.descend(pop, self.improvement, self.batch, levels)

    def iterate(self):
        if self.lost:  # a non-finite current solution tells nothing about its neighbors: start elsewhere
            self.restarts += 1
            trial = self.random_population(1)
        else:
            code = self.nb.random_moves(self.pop.X[0], self.k, self.rng, self.shaking == "distinct", level=0)
            trial = self.evaluate(code[None, :])
        if self.variant != "reduced":
            trial = self._descend(trial)
        if self.better(trial, self.pop)[0]:
            self.pop, self.k = trial, 1
        else:
            self.k = self.k + 1 if self.k < self._k_max else 1
