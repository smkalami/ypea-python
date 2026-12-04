"""Iterated local search."""

from __future__ import annotations

import numpy as np

from ..algorithm import check, is_int, is_real
from ..variables import Permutation, _ranks_to_codes
from .local_search import LocalSearch


class ILS(LocalSearch):
    """Iterated local search (Lourenço, Martin and Stützle 2003).

    Each iteration perturbs the current local optimum with ``strength`` random moves, runs a
    local search from the result to a new local optimum (hill climbing over all move kinds,
    first or best improvement, halving the Real step down to ``step_min``), and keeps the
    new local optimum by the ``acceptance`` rule:

    - "better": only when it is better than the current one.
    - "restart" (default): as "better", and after ``restart_after`` iterations without a new
      best solution, the search starts again from a random solution.
    - "random_walk": always.
    - "lsmc": when it is better, otherwise with probability exp(-d / temperature), where d is
      how much worse it is relative to the current value (as in simulated annealing at a
      fixed temperature). When either solution is infeasible, only a better one is kept.

    Parameters
    ----------
    strength : random moves per perturbation (default 3)
    perturbation : "random" (default, moves of any kind, each touching different elements)
        or "double_bridge" (permutations are cut into four parts A B C D and rejoined as
        A C B D, the classic TSP kick; other variables get random moves)
    acceptance : "restart" (default), "better", "random_walk" or "lsmc"
    restart_after : iterations without a new best before a restart (default 100)
    temperature : relative temperature of "lsmc" (default 0.01)
    improvement : "first" (default) or "best" improvement in the local search
    batch, candidate_size, moves, real_moves, step, step_min : as in ``HillClimbing``

    Reference: H. R. Lourenço, O. C. Martin and T. Stützle, "Iterated local search", in
    Handbook of Metaheuristics, 2003, 321 to 353.
    """

    name = "Iterated Local Search"
    short_name = "ILS"
    renamed = {"strategy": ("improvement", None)}

    def __init__(self, *, strength=3, perturbation="random", acceptance="restart", restart_after=100,
                 temperature=0.01, improvement="first", batch=10, step_min=1e-8, **kwargs):
        self.strength = strength
        self.perturbation = perturbation
        self.acceptance = acceptance
        self.restart_after = restart_after
        self.temperature = temperature
        self.improvement = improvement
        self.batch = batch
        self.step_min = step_min
        super().__init__(**kwargs)

    def validate(self):
        super().validate()
        check(is_int(self.strength, 1), "strength must be a positive integer")
        check(self.perturbation in ("random", "double_bridge"), "perturbation must be 'random' or 'double_bridge'")
        check(self.acceptance in ("restart", "better", "random_walk", "lsmc"),
              "acceptance must be 'restart', 'better', 'random_walk' or 'lsmc'")
        check(is_int(self.restart_after, 1), "restart_after must be a positive integer")
        check(is_real(self.temperature, 0) and self.temperature > 0, "temperature must be positive")
        check(self.improvement in ("first", "best"), "improvement must be 'first' or 'best'")
        check(is_int(self.batch, 1), "batch must be a positive integer")
        check(is_real(self.step_min, 0) and 0 < self.step_min <= self.step, "step_min must be in (0, step]")

    def check_problem(self, problem):
        super().check_problem(problem)
        if self.perturbation == "double_bridge":
            check(any(isinstance(v, Permutation) and v.n >= 4 for v in problem.vars),
                  "double_bridge needs a Permutation variable with at least 4 items")

    def initialize(self):
        super().initialize()
        self.stall = 0
        self.pop = self._descend(self.pop)

    def _descend(self, pop):
        return self.descend(pop, self.improvement, self.batch)

    def perturb(self, code):
        rest = self.strength
        if self.perturbation == "double_bridge":
            code = code.copy()
            a = 0
            for v in self.problem.vars:
                if isinstance(v, Permutation) and v.n >= 4:
                    for r in range(v.rows):
                        lo = a + r * v.n
                        perm = np.argsort(code[lo:lo + v.n], kind="stable")
                        i, j, k = np.sort(self.rng.permutation(v.n - 1)[:3] + 1)
                        new = np.concatenate([perm[:i], perm[j:k], perm[i:j], perm[k:]])
                        code[lo:lo + v.n] = _ranks_to_codes(new[None, :], v.n)[0]
                a += v.code_size
            rest = self.strength if any(not isinstance(v, Permutation) for v in self.problem.vars) else 0
        if rest:
            code = self.nb.random_moves(code, rest, self.rng, distinct=True)
        return code

    def _accept(self, trial):
        if self.better(trial, self.pop)[0] or self.acceptance == "random_walk":
            return True
        if self.acceptance != "lsmc" or not (np.isfinite(trial.V[0]) and trial.V[0] <= 0 and self.pop.V[0] <= 0):
            return False
        cur, new = self.min_keys(self.pop)[0], self.min_keys(trial)[0]
        if not (np.isfinite(cur) and np.isfinite(new)):
            return False
        d = (new - cur) / max(abs(cur), 1e-12)
        return bool(self.rng.random() < np.exp(-d / self.temperature))

    def iterate(self):
        before = self.best.copy()  # the evaluations below update the best
        if self.lost:  # a non-finite current solution tells nothing about its neighbors: start elsewhere
            self.restarts += 1
            trial = self.random_population(1)
        else:
            trial = self.evaluate(self.perturb(self.pop.X[0])[None, :])
        trial = self._descend(trial)
        if self.lost or self._accept(trial):
            self.pop = trial
        self.stall = 0 if self.better(self.best, before)[0] else self.stall + 1
        if self.acceptance == "restart" and self.stall >= self.restart_after and not self.stopped:
            self.restarts += 1
            self.stall = 0
            self.pop = self._descend(self.random_population(1))
