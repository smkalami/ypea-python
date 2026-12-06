"""Several algorithms run one after another on one budget."""

from __future__ import annotations

import copy
import time

import numpy as np

from ..algorithm import Algorithm, check, is_real


def new_stage(parent, alg, evaluator=None):
    """A copy of ``alg`` (settings only, so runs stay independent) set up to run inside
    ``parent``'s run: the same problem, generator and evaluations."""
    st = copy.copy(alg)
    st.problem, st.seed, st.rng = parent.problem, parent.seed, parent.rng
    st.evaluator = parent.evaluator if evaluator is None else evaluator
    st.iter, st.pop, st._hist, st._stop_request, st._t0 = 0, None, [], None, time.perf_counter()
    st._x0 = None
    st._nfe0 = st.evaluator.nfe  # progress and schedules count from the start of the stage
    return st


class _Watch:
    """Passes evaluations to the evaluator and keeps the best population row seen."""

    def __init__(self, evaluator, algorithm):
        self.evaluator, self.algorithm, self.best = evaluator, algorithm, None

    def __call__(self, X):
        pop = self.evaluator(X)
        i = self.algorithm.argbest(pop)
        if self.best is None or self.algorithm.better(pop[i:i + 1], self.best)[0]:
            self.best = pop[i:i + 1].copy()
        return pop

    def __getattr__(self, name):
        return getattr(self.evaluator, name)


def improve(parent, pop):
    """The memetic step: each row of ``pop`` is improved, with probability
    ``local_search_prob``, by a short run of ``parent.local_search`` started from it, and
    replaced in place by the best solution of that run when it is better."""
    ev = parent.evaluator
    chosen = np.flatnonzero(parent.rng.random(len(pop)) < parent.local_search_prob)
    for i in chosen:
        if ev.stop_reason is not None or not np.isfinite(pop.V[i]):
            break
        budget = ev.max_nfe
        end = ev.nfe + parent.local_search_nfe
        ev.max_nfe = end if budget is None else min(budget, end)
        watch = _Watch(ev, parent)
        st = new_stage(parent, parent.local_search, watch)
        st._x0 = pop.X[i:i + 1].copy()
        if st.max_nfe is None:
            st.max_nfe = ev.max_nfe - ev.nfe
        try:
            st.initialize()
            while ev.stop_reason is None and not st._stop_request and (st.max_iter is None or st.iter < st.max_iter):
                st.iter += 1
                before = ev.nfe
                st.iterate()
                if ev.nfe == before:
                    break
        finally:
            ev.max_nfe = budget
            if ev.stop_reason == "max_nfe" and (budget is None or ev.nfe < budget):
                ev.stop_reason = None  # the local search's budget ended, not the run's
        if watch.best is not None and parent.better(watch.best, pop[i:i + 1])[0]:
            pop.X[i], pop.F[i], pop.V[i] = watch.best.X[0], watch.best.F[0], watch.best.V[0]


class Sequence(Algorithm):
    """Runs ``stages`` (algorithms) one after another, as one run.

    All stages share the evaluations, the best solution, the trace and the budget, and the
    run gives one Result. Each stage starts from the solutions the previous stage ended with,
    passed as its ``x0``: the best ``pop_size`` of its final population, or the best one when
    the next stage takes a single solution or chooses its own population size. ``x0`` of the
    Sequence goes to the first stage.

    A stage ends at its own ``max_iter``, ``max_nfe`` (counted within the stage), ``max_time``
    or stop request (for example a hill climbing local optimum), or when its share of the
    budget is used. The last stage takes the rest of the budget. A stage with no limit and no
    share runs the default 100 iterations, except the last one. ``max_nfe``, ``max_iter``,
    ``target`` and ``max_time`` of the Sequence are limits of the whole run. Iterations are
    counted across the stages.

    Parameters
    ----------
    stages : list of algorithms, run in this order
    shares : None (default, each stage ends by its own limits) or one fraction of the
        Sequence's ``max_nfe`` per stage, summing to 1, for example [0.8, 0.2]

    ``Result.extra["stages"]`` lists each stage with the iterations and evaluations where it
    started and ended, its stop reason, and its own extra results.

    Example: ``ypea.Sequence([ypea.GA(), ypea.HillClimbing()], shares=[0.8, 0.2], max_nfe=20_000)``
    """

    name = "Sequence"
    short_name = "Sequence"
    auto_pop_size = True
    memetic = False  # each stage takes its own local_search
    default_max_iter = None  # without limits of its own, the stages decide when the run ends

    def __init__(self, stages, *, shares=None, pop_size=None, **kwargs):
        if pop_size is not None:
            raise ValueError("Sequence takes no pop_size: set it on each stage")
        self.stages = stages
        self.shares = shares
        super().__init__(pop_size=pop_size, **kwargs)

    @property
    def objectives(self):
        kinds = {getattr(s, "objectives", "single") for s in self.stages} if isinstance(self.stages, list) else set()
        single = all(k in ("single", "both") for k in kinds)
        multi = all(k in ("multi", "both") for k in kinds)
        return "both" if single and multi else "single" if single else "multi" if multi else "none"

    @property
    def full_name(self):
        return "Sequence of " + ", ".join(s.short_name for s in self.stages)

    def validate(self):
        super().validate()
        check(isinstance(self.stages, list) and len(self.stages) > 0
              and all(isinstance(s, Algorithm) for s in self.stages), "stages must be a non-empty list of algorithms")
        check(self.objectives != "none", "the stages must all solve single-objective or all multi-objective problems")
        for s in self.stages:
            s.validate()
        if self.shares is not None:
            sh = self.shares
            check(isinstance(sh, (list, tuple)) and len(sh) == len(self.stages)
                  and all(is_real(v, 0, 1) for v in sh) and abs(sum(sh) - 1) < 1e-9,
                  "shares must be one fraction per stage, summing to 1")
            check(self.max_nfe is not None, "shares need max_nfe")

    def check_problem(self, problem):
        for s in self.stages:
            if s.x0 is not None:
                s._start_codes(problem)
            s.check_problem(problem)

    def result_extra(self):
        return {"stages": self.log}

    # stages

    def initialize(self):
        self._max_nfe = self.evaluator.max_nfe  # the whole run's budget
        self._ends = None
        if self.shares is not None:
            self._ends = [int(round(c * self.max_nfe)) for c in np.cumsum(self.shares)]
        self.log = []
        self.k = -1
        self._next_stage(self._x0)

    def _stage_end_nfe(self, k, stage):
        if k == len(self.stages) - 1:
            return self._max_nfe
        ends = [e for e in (self._max_nfe, None if self._ends is None else self._ends[k],
                            None if stage.max_nfe is None else self.nfe + stage.max_nfe) if e is not None]
        return min(ends) if ends else None

    def _next_stage(self, x0):
        """End the current stage (if any) and start the next ones until one runs."""
        while True:
            if self.k >= 0:
                self.log[-1].update(end_iteration=self.iter, end_nfe=self.nfe,
                                    stop_reason=self._stage_reason, extra=self.stage.result_extra())
                ev = self.evaluator
                if ev.stop_reason == "max_nfe" and (self._max_nfe is None or self.nfe < self._max_nfe):
                    ev.stop_reason = None  # the stage's share ended, not the run's budget
                if self.k == len(self.stages) - 1 or ev.stop_reason is not None:
                    self.request_stop(ev.stop_reason or self._stage_reason)
                    return
                x0 = self._handoff(self.stage, self.stages[self.k + 1])
            self.k += 1
            st = new_stage(self, self.stages[self.k])
            self.stage = st
            end = self._stage_end_nfe(self.k, st)
            self.evaluator.max_nfe = end
            last = self.k == len(self.stages) - 1
            if end is not None and st.max_nfe is None and (self._ends is not None or last):
                st.max_nfe = end - self.nfe  # its budget, for schedules that must end with the stage
            self.log.append({"stage": self.k, "algorithm": st.short_name, "start_iteration": self.iter,
                             "start_nfe": self.nfe})
            st._x0 = x0 if x0 is not None or self.k > 0 else st._start_codes(self.problem)
            self._start_nfe = self.nfe
            st.initialize()
            self.pop = st.pop
            if not self._stage_done():
                return

    def _handoff(self, done, nxt):
        pop = done.pop
        if pop is None or len(pop) == 0:
            return None if self.best is None else self.best.X
        if self.problem.n_obj > 1:
            order = np.argsort(self.nondominated_sort(pop), kind="stable")
        else:
            order = self.argsort(pop)
        k = nxt.pop_size if isinstance(nxt.pop_size, int) and not nxt.auto_pop_size else 1
        return pop.X[order[:min(k, len(pop))]]

    def _stage_done(self):
        st, last = self.stage, self.k == len(self.stages) - 1
        reason = None
        if self.evaluator.stop_reason is not None:
            reason = self.evaluator.stop_reason
        elif st._stop_request:
            reason = st._stop_request
        elif st.max_iter is not None and st.iter >= st.max_iter:
            reason = "max_iter"
        elif not last and self._ends is None and st.iter_limit is not None and st.iter >= st.iter_limit:
            reason = "max_iter"  # the default 100 iterations of a stage without limits
        elif st.max_time is not None and time.perf_counter() - st._t0 >= st.max_time:
            reason = "max_time"
        self._stage_reason = reason
        return reason is not None

    def iterate(self):
        st = self.stage
        before = self.nfe
        st.iter += 1
        st.iterate()
        self.pop = st.pop
        if self.nfe == before and not st._stop_request:
            st._stop_request = "no_evaluations"
        if self._stage_done():
            self._next_stage(None)
