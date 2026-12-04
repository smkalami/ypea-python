"""Greedy randomized adaptive search procedure."""

from __future__ import annotations

from ..algorithm import check, is_int, is_real
from ..construction import Construction
from .local_search import LocalSearch


class GRASP(LocalSearch):
    """Greedy randomized adaptive search procedure (Feo and Resende 1995).

    Each iteration builds one solution step by step and improves it with a local search (hill
    climbing over all move kinds, first or best improvement). A step chooses uniformly among
    the restricted candidate list: the allowed choices whose greedy value is at least
    g_max - alpha (g_max - g_min). alpha 0 is greedy, 1 is random. The greedy values come from
    ``heuristic``, in the format of the ant colony algorithms (see Ant colony optimization),
    and for sequences they depend on the item placed last. Without a heuristic every choice
    has the same value, and GRASP becomes a random restart local search. The best solution
    over all iterations is the result. ``x0`` is improved first, before the first
    construction.

    Like the ant colony algorithms, it builds discrete solutions: Real and FixedSum variables
    are not supported.

    Parameters
    ----------
    heuristic : None, a dict of variable name to array, or a function of the problem that
        returns one (as in the ant colony algorithms, see Ant colony optimization)
    alpha : None (default, a new alpha drawn uniformly in [0, 1] for each construction, as
        in later GRASP work) or a fixed value in [0, 1]
    pheromone, tour, order : the construction tables, as in the ant colony algorithms (the name
        "pheromone" is kept so both use the same tables)
    improvement : "first" (default) or "best" improvement in the local search
    batch, candidate_size, moves, step, real_moves : as in ``HillClimbing``

    References: T. A. Feo and M. G. C. Resende, "Greedy randomized adaptive search
    procedures", Journal of Global Optimization 6, 1995, 109 to 133. M. G. C. Resende and
    C. C. Ribeiro, "Greedy randomized adaptive search procedures", in Handbook of
    Metaheuristics, 2003, 219 to 249.
    """

    name = "Greedy Randomized Adaptive Search Procedure"
    short_name = "GRASP"
    renamed = {"strategy": ("improvement", None)}

    def __init__(self, *, heuristic=None, alpha=None, pheromone="successor", tour=False, order="random",
                 improvement="first", batch=10, **kwargs):
        self.heuristic = heuristic
        self.alpha = alpha
        self.pheromone = pheromone
        self.tour = tour
        self.order = order
        self.improvement = improvement
        self.batch = batch
        super().__init__(**kwargs)

    def validate(self):
        super().validate()
        check(self.heuristic is None or isinstance(self.heuristic, dict) or callable(self.heuristic),
              "heuristic must be None, a dict of variable name to array, or a function of the problem")
        check(self.alpha is None or is_real(self.alpha, 0, 1), "alpha must be None or in [0, 1]")
        check(self.pheromone in ("successor", "position"), "pheromone must be 'successor' or 'position'")
        check(isinstance(self.tour, bool), "tour must be True or False")
        check(self.order in ("random", "fixed"), "order must be 'random' or 'fixed'")
        check(self.improvement in ("first", "best"), "improvement must be 'first' or 'best'")
        check(is_int(self.batch, 1), "batch must be a positive integer")

    @property
    def step_min(self):  # discrete variables only: the Real step never halves
        return self.step

    def _construction(self, problem):
        cons = Construction(problem, self.pheromone, self.tour, self.order)
        h = self.heuristic(problem) if callable(self.heuristic) else self.heuristic
        check(h is None or isinstance(h, dict), "the heuristic function must return None or a dict")
        return cons, cons.heuristic(h)

    def check_problem(self, problem):
        super().check_problem(problem)
        self._construction(problem)

    def initialize(self):
        self.nb = self._neighborhood(self.problem)
        self.restarts = 0
        self.cons, self.greedy = self._construction(self.problem)
        if self._x0 is not None:
            self.pop = self.descend(self.initial_population(1), self.improvement, self.batch)
        else:
            self.pop = None
            self.iterate()

    def result_extra(self):
        return {}

    def iterate(self):
        alpha = self.rng.random() if self.alpha is None else self.alpha
        trial = self.evaluate(self.cons.build(self.greedy, 1, self.rng, rcl=alpha))
        self.pop = self.descend(trial, self.improvement, self.batch)
