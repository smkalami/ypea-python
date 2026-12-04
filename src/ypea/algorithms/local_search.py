"""Hill climbing, and the base class of the single-solution local search methods."""

from __future__ import annotations

import numpy as np

from ..algorithm import Algorithm, check, is_int, is_real
from ..neighborhoods import ProblemNeighborhood


class LocalSearch(Algorithm):
    """Base class of the methods that move one solution through its neighborhood
    (``ypea.neighborhoods``). They keep one current solution, so ``pop_size`` is 1."""

    memetic = False

    def __init__(self, *, moves=None, candidate_size=1000, real_moves="coordinate", step=0.1, pop_size=1,
                 **kwargs):
        self.moves = moves
        self.candidate_size = candidate_size
        self.real_moves = real_moves
        self.step = step
        super().__init__(pop_size=pop_size, **kwargs)

    def validate(self):
        super().validate()
        check(self.pop_size == 1, f"{self.short_name} improves one solution, so pop_size must be 1")
        check(self.moves is None or isinstance(self.moves, dict),
              "moves must be a dict of variable name or type to move kinds, or None")
        check(is_int(self.candidate_size, 1), "candidate_size must be a positive integer")
        check(self.real_moves in ("coordinate", "gaussian"), "real_moves must be 'coordinate' or 'gaussian'")
        check(is_real(self.step, 0, 1) and self.step > 0, "step must be in (0, 1]")

    def check_problem(self, problem):
        self._neighborhood(problem)  # raises for unknown move kinds or types

    def _neighborhood(self, problem, **kw):
        return ProblemNeighborhood(problem, self.moves, real_moves=self.real_moves, step=self.step, **kw)

    def initialize(self):
        self.nb = self._neighborhood(self.problem, **self._neighborhood_options())
        self.restarts = 0
        self.pop = self.initial_population(1)

    def _neighborhood_options(self):
        return {}

    def result_extra(self):
        return {"restarts": self.restarts}

    @property
    def lost(self):
        """True when the current solution has a non-finite objective value (stored as the worst)."""
        return not np.all(np.isfinite(self.pop.F))

    @property
    def stopped(self):
        return self.evaluator.stop_reason is not None

    def candidates(self, pop, level=None, shuffle=False):
        code = pop.X[0]
        values = self.nb.values(code)
        moves, codes = self.nb.candidates(code, values, self.candidate_size, self.rng, level, shuffle)
        return values, moves, codes

    def chunks(self, pop, improvement, batch, level=None):
        """The neighbors of one pass, as code batches: the whole candidate list at once
        (``"best"``), or ``batch`` at a time in random order (``"first"``). A neighborhood
        larger than ``candidate_size`` is sampled batch by batch, so a pass that finds an
        improvement early draws only what it evaluates."""
        code = pop.X[0]
        values = self.nb.values(code)
        size = self.nb.pass_size(values, level)
        if improvement == "best" or size <= self.candidate_size:
            _, codes = self.nb.candidates(code, values, self.candidate_size, self.rng, level, improvement == "first")
            step = max(len(codes), 1) if improvement == "best" else batch
            for start in range(0, len(codes), step):
                yield codes[start:start + step]
            return
        drawn, limit = 0, min(self.candidate_size, size)
        while drawn < limit:
            n = min(batch, limit - drawn)
            drawn += n
            yield self.nb.candidates(code, values, n, self.rng, level)[1]

    def improve(self, pop, improvement, batch, level=None):
        """One pass over the neighbors of ``pop``: the first improving one or the best one.
        None at a local optimum."""
        for codes in self.chunks(pop, improvement, batch, level):
            if self.stopped:
                return None
            trial = self.evaluate(codes)
            i = self.argbest(trial)
            if self.better(trial[i], pop)[0]:
                if improvement == "first":
                    i = int(np.flatnonzero(self.better(trial, pop))[0])
                return trial[i]
        return None


    def descend(self, pop, improvement, batch, levels=(None,)):
        """Local search from ``pop`` to a local optimum, or until the budget ends. With several
        ``levels`` (move kinds, VND), it goes back to the first level after each improvement.
        With Real variables, a local optimum halves the step down to ``step_min``."""
        levels = list(levels)
        while True:
            level = 0
            while level < len(levels) and not self.stopped:
                new = self.improve(pop, improvement, batch, levels[level])
                if new is None:
                    level += 1
                else:
                    pop, level = new, 0
            if self.stopped or not (self.nb.has_real and self.nb.step / 2 >= self.step_min):
                break
            self.nb.step /= 2
        self.nb.step = self.step
        return pop


class HillClimbing(LocalSearch):
    """Hill climbing (local search) with random restarts.

    The current solution moves to an improving neighbor: the first one found
    (``improvement="first"``, neighbors tried in random order, ``batch`` at a time) or the best
    of the candidate list (``"best"``). The candidate list is the whole neighborhood when it
    has at most ``candidate_size`` moves, otherwise a random sample of that size. With
    Real variables, a local optimum halves the step, down to ``step_min``. At a local
    optimum the search restarts from a random solution (``restart=True``) or stops with the
    stop reason "local_optimum". The best solution is kept across restarts.

    One iteration evaluates one batch of neighbors (the whole candidate list with
    ``improvement="best"``).

    Parameters
    ----------
    improvement : "first" (default) or "best" improvement
    batch : neighbors evaluated together with first improvement (default 10). batch=1
        gives slightly better results per evaluation and suits expensive objectives, but
        is several times slower when evaluations are cheap
    candidate_size : most neighbors per pass, a random sample when the neighborhood is
        larger (default 1000)
    moves : the move kinds of each variable, as a dict of variable name or type to a tuple
        of kinds, for example ``{ypea.Permutation: ("inversion",)}``. None (default) uses
        every kind of ``ypea.neighborhoods``.
    real_moves : "coordinate" (default, one component moves by plus or minus the step) or
        "gaussian" (all components get Gaussian noise of that size)
    step : first Real step as a fraction of each range (default 0.1)
    step_min : smallest Real step (default 1e-8)
    restart : restart at a local optimum (default True)

    References: P. Hansen and N. Mladenović, "Variable neighborhood search", in Handbook of
    Metaheuristics, 2003, Section 2 (first and best improvement).
    """

    name = "Hill Climbing"
    short_name = "HC"
    renamed = {"strategy": ("improvement", None)}

    def __init__(self, *, improvement="first", batch=10, step_min=1e-8, restart=True, **kwargs):
        self.improvement = improvement
        self.batch = batch
        self.step_min = step_min
        self.restart = restart
        super().__init__(**kwargs)

    def validate(self):
        super().validate()
        check(self.improvement in ("first", "best"), "improvement must be 'first' or 'best'")
        check(is_int(self.batch, 1), "batch must be a positive integer")
        check(is_real(self.step_min, 0) and 0 < self.step_min <= self.step, "step_min must be in (0, step]")
        check(isinstance(self.restart, bool), "restart must be True or False")

    def initialize(self):
        super().initialize()
        self._scan()

    def _scan(self):
        self._chunks = self.chunks(self.pop, self.improvement, self.batch)
        self._next = next(self._chunks, None)

    def iterate(self):
        while self._next is None:  # local optimum: smaller step, restart or stop
            if self.nb.has_real and self.nb.step / 2 >= self.step_min:
                self.nb.step /= 2
            elif not self.restart:
                self.request_stop("local_optimum")
                return
            else:
                self.restarts += 1
                self.nb.step = self.step
                self.pop = self.random_population(1)
                self._scan()
                return
            self._scan()
        trial = self.evaluate(self._next)
        good = np.flatnonzero(self.better(trial, self.pop))
        if len(good):
            self.pop = trial[self.argbest(trial) if self.improvement == "best" else int(good[0])]
            self._scan()
        elif self.lost and self.restart:  # no information around a non-finite solution
            self._next = None
            self.nb.step = self.step_min
        else:
            self._next = next(self._chunks, None)
