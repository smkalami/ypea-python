"""Base class for all algorithms."""

from __future__ import annotations

import functools
import inspect
import numbers
import time
import warnings

import numpy as np

from .evaluation import Evaluator, StopRun
from .population import Individual, Population
from .problem import Problem, Solution
from .random import StudioRng
from .result import Evaluations, Front, History, Result


def check(cond, message):
    if not cond:
        raise ValueError(message)


def is_int(x, low=None):
    return isinstance(x, numbers.Integral) and not isinstance(x, bool) and (low is None or x >= low)


def is_real(x, low=None, high=None):
    ok = isinstance(x, numbers.Real) and not isinstance(x, bool) and np.isfinite(x)
    return ok and (low is None or x >= low) and (high is None or x <= high)


def rename_settings(cls, settings):
    """A copy of the dict ``settings`` with the old names of ``cls.renamed`` translated to the
    new ones, with a DeprecationWarning for the caller of the function that calls this."""
    settings = dict(settings)
    for old, (new, values) in getattr(cls, "renamed", {}).items():
        if old not in settings:
            continue
        if new in settings:
            raise TypeError(f"give {new!r} or its old name {old!r}, not both")
        value = settings[new] = settings.pop(old)
        hint = new
        if values and isinstance(value, bool):
            settings[new] = values[value]
            hint = f"{new}={values[value]!r}"
        warnings.warn(f"{cls.__name__}: {old!r} is deprecated and will be removed in ypea 2.0, use {hint}",
                      DeprecationWarning, stacklevel=3)
    return settings


def _accept_renamed(init):
    """Wrap ``__init__`` so the old setting names of ``renamed`` still work, with a warning."""
    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        return init(self, *args, **rename_settings(type(self), kwargs))
    return wrapper


class Algorithm:
    """Base class. Subclasses implement ``initialize()`` and ``iterate()``.

    Common settings
    ---------------
    max_iter : int or None
        Maximum number of iterations. If None (the default), the run is limited only by
        ``max_nfe`` and ``max_time``, and when neither is set, ``max_iter`` is 100.
    pop_size : int
        Population size.
    max_nfe : int or None
        Maximum number of objective function evaluations. Never exceeded.
    target : float or None
        Stop when a feasible solution at least this good is found.
    max_time : float or None
        Stop after this many seconds (checked between iterations).
    display : bool
        Print one line per iteration.
    x0 : starting solutions, or None
        One solution or a list of them: code arrays in [0, 1] (shape (d,) or (k, d)),
        decoded solutions (a ``Solution`` or a dict of variable values), ``Individual``
        objects, or a ``Result`` (its best solution, or its front with several
        objectives). They become the first members of the initial population, and the
        rest is random. Restarts stay random. None (default) starts at random.
    local_search : an algorithm, or None (default)
        Makes the run memetic: each newly evaluated solution is improved, with probability
        ``local_search_prob`` (default 0.1), by a short run of this algorithm (for example
        ``HillClimbing()``) of at most ``local_search_nfe`` evaluations (default 100),
        started from it. A better solution replaces it (Lamarckian). The evaluations count
        toward the budget. Not for the single-solution methods and Sequence.

    Inside ``initialize()`` and ``iterate()`` a subclass can use ``self.rng``,
    ``self.problem``, ``self.pop``, ``self.iter``, ``self.nfe``, ``self.best`` and the
    helpers below. The best solution so far is tracked automatically.

    ``objectives`` says which problems the algorithm solves: "single" (one objective),
    "multi" (several) or "both". ``solve`` and ``ask_tell`` check it. An algorithm that
    solves several objectives reads the archive of non-dominated solutions as
    ``self.front`` (``self.best`` is then None), and may take a ``max_archive`` setting
    (stored under that name), which limits the archive by crowding distance.
    """

    name = "Abstract Algorithm"
    short_name = "ALG"

    #: "single", "multi" or "both": the number of objectives the algorithm handles
    objectives = "single"

    #: evaluations already used when this algorithm started: 0 for a run, the count at the
    #: start of the stage inside a Sequence or a local search, whose max_nfe is its own share
    _nfe0 = 0

    #: old setting names that still work, with a DeprecationWarning, until ypea 2.0:
    #: {old name: (new name, {old bool value: new value} or None)}
    renamed = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.renamed and "__init__" in vars(cls):
            cls.__init__ = _accept_renamed(cls.__init__)

    def __init__(self, *, max_iter=None, pop_size=100, max_nfe=None, target=None,
                 max_time=None, display=False, x0=None, local_search=None, local_search_prob=0.1,
                 local_search_nfe=100):
        self.max_iter = max_iter
        self.pop_size = pop_size
        self.max_nfe = max_nfe
        self.target = target
        self.max_time = max_time
        self.display = display
        self.x0 = x0
        self.local_search = local_search
        self.local_search_prob = local_search_prob
        self.local_search_nfe = local_search_nfe
        self.validate()

    #: False for algorithms that cannot take ``local_search`` (single-solution methods, Sequence)
    memetic = True

    #: iterations used when no limit at all is given
    default_max_iter = 100

    #: True for algorithms that choose their own population size when pop_size is None
    auto_pop_size = False

    @property
    def iter_limit(self):
        """The iteration limit in effect: ``max_iter``, or 100 when no limit is set at all."""
        if self.max_iter is None and self.max_nfe is None and self.max_time is None:
            return self.default_max_iter
        return self.max_iter

    def planned_iterations(self, evals_per_iter):
        """Expected number of iterations, for schedules that must end with the run
        (for example the SA temperature). Uses whichever limit binds first."""
        limits = [self.iter_limit] if self.iter_limit is not None else []
        if self.max_nfe is not None:
            limits.append(int(np.ceil(self.max_nfe / max(evals_per_iter, 1))))
        return max(min(limits), 1) if limits else self.default_max_iter

    def progress(self) -> float:
        """Fraction of the run used before the current iteration, from 0 to 1: the largest
        of nfe / max_nfe, (iter - 1) / (iteration limit - 1) and elapsed / max_time. Use it
        for schedules that must end when the run ends, whichever limit stops it."""
        parts = []
        if self.max_nfe is not None:
            parts.append((self.nfe - self._nfe0) / self.max_nfe)
        if self.iter_limit is not None:
            parts.append((self.iter - 1) / max(self.iter_limit - 1, 1))
        if self.max_time is not None:
            parts.append((time.perf_counter() - self._t0) / self.max_time)
        return float(min(max(parts), 1.0)) if parts else 0.0

    @property
    def full_name(self):
        return f"{self.name} ({self.short_name})"

    def params(self) -> dict:
        """The settings of this algorithm (the arguments of its constructor)."""
        names = []
        for cls in type(self).__mro__:
            if "__init__" in vars(cls):
                names += [p for p in inspect.signature(cls.__init__).parameters
                          if p not in ("self", "args", "kwargs") and p not in names]
        return {n: getattr(self, n) for n in names if hasattr(self, n)}

    def __getstate__(self):
        # settings only: run state may hold a lambda objective or an executor
        names = self.params()
        return {k: v for k, v in self.__dict__.items() if k in names}

    def __repr__(self):
        args = ", ".join(f"{k}={v!r}" for k, v in self.params().items())
        return f"{type(self).__name__}({args})"

    def validate(self):
        """Check the settings. Subclasses extend it and call ``super().validate()``."""
        check(self.max_iter is None or is_int(self.max_iter, 1), "max_iter must be a positive integer or None")
        check(is_int(self.pop_size, 1) or (self.auto_pop_size and self.pop_size is None),
              "pop_size must be a positive integer" + (" or None" if self.auto_pop_size else ""))
        check(self.max_nfe is None or is_int(self.max_nfe, 1), "max_nfe must be a positive integer or None")
        check(self.target is None or is_real(self.target), "target must be a number or None")
        check(self.max_time is None or is_real(self.max_time, 0), "max_time must be a positive number or None")
        check(getattr(self, "max_archive", None) is None or is_int(self.max_archive, 1),
              "max_archive must be a positive integer or None")
        check(self.local_search is None or isinstance(self.local_search, Algorithm),
              "local_search must be an algorithm, for example ypea.HillClimbing(), or None")
        check(self.local_search is None or self.memetic, f"{self.short_name} does not take local_search")
        check(is_real(self.local_search_prob, 0, 1), "local_search_prob must be in [0, 1]")
        check(is_int(self.local_search_nfe, 1), "local_search_nfe must be a positive integer")

    # running

    def solve(self, problem: Problem, *, seed=None, callbacks=(), executor=None, keep_evaluations=False) -> Result:
        """Solve ``problem`` and return a ``Result``.

        seed : int, numpy Generator, ypea.StudioRng, or None
            The same integer seed gives the same result. (A NumPy Generator is consumed by
            the run.) A ``StudioRng`` draws the same numbers as YPEA Studio, and each run
            starts its stream from the beginning, so the same object gives the same result.
        callbacks : list of callables
            Each is called as ``cb(algorithm)`` after every iteration. A callback that
            returns True stops the run. Objects may also define ``on_start(algorithm)``
            and ``on_end(algorithm, result)``.
        executor : concurrent.futures.Executor, optional
            Evaluate solutions in parallel (not used for vectorized problems).
        keep_evaluations : bool
            Keep every evaluated solution in ``Result.evaluations`` (off by default,
            because it needs memory for all of them).
        """
        self._check(problem)
        if problem.objective is None:
            raise ValueError("this problem has no objective: evaluate its solutions with ask_tell()")
        return self._run(problem, seed, callbacks, Evaluator(problem, self.max_nfe, self.target, executor,
                                                             **self._evaluator_options(keep_evaluations)))

    def _evaluator_options(self, keep_evaluations):
        return {"max_archive": getattr(self, "max_archive", None), "keep_evaluations": bool(keep_evaluations)}

    def ask_tell(self, problem: Problem, *, seed=None, callbacks=(), keep_evaluations=False):
        """Start a run whose solutions you evaluate yourself, and return its ``AskTell`` handle.

        ``ask()`` gives the next batch of decoded solutions, ``tell(values)`` takes their
        objective values, and ``result()`` gives the same ``Result`` that ``solve`` gives
        when the values are the same. ``seed`` and ``callbacks`` are as in ``solve``. The
        run uses a copy of this algorithm, so the algorithm can start other runs meanwhile.
        The problem may have ``objective=None``. ``keep_evaluations`` is as in ``solve``.
        """
        from .ask_tell import AskTell

        self._check(problem)
        return AskTell(self, problem, seed, callbacks, keep_evaluations)

    def _check(self, problem):
        if not isinstance(problem, Problem):
            raise TypeError("problem must be a ypea.Problem")
        self.validate()
        m = problem.n_obj
        if m > 1 and self.objectives == "single":
            raise ValueError(f"{self.short_name} solves single-objective problems, and this problem has {m} "
                             "objectives. Use a multi-objective algorithm, or turn the problem into a single "
                             "objective one with ypea.scalarize(problem, weights)")
        if m == 1 and self.objectives == "multi":
            raise ValueError(f"{self.short_name} solves multi-objective problems, and this problem has one objective")
        if m > 1 and self.target is not None:
            raise ValueError("target needs a single-objective problem")
        self._start_codes(problem)
        self.check_problem(problem)
        if self.local_search is not None:
            self.local_search._check(problem)

    def _start_codes(self, problem):
        """``x0`` as codes of shape (k, d), or None."""
        if self.x0 is None:
            return None

        def one(item):
            if isinstance(item, Result):
                return item.best.position if item.best is not None else item.front.positions
            if isinstance(item, Individual):
                return item.position
            if isinstance(item, (dict, Solution)):
                try:
                    return problem.encode(item)
                except (KeyError, AttributeError, ValueError, TypeError) as e:
                    raise ValueError(f"x0: a solution does not fit the problem's variables ({e})") from e
            return item

        objects = (Result, Individual, dict, Solution)
        x0 = self.x0
        items = [x0] if isinstance(x0, objects) else list(x0) if isinstance(x0, (list, tuple)) and any(
            isinstance(e, objects) for e in x0) else None
        try:
            X = (np.asarray(x0, dtype=float) if items is None
                 else np.concatenate([np.asarray(one(e), dtype=float).reshape(-1, problem.code_size) for e in items]))
        except ValueError as e:
            raise ValueError(f"x0 must hold code vectors of length {problem.code_size} or solutions ({e})") from e
        X = X.reshape(1, -1) if X.ndim == 1 else X
        check(X.ndim == 2 and X.shape[1] == problem.code_size and len(X),
              f"x0 must hold code vectors of length {problem.code_size}, got shape {np.shape(x0)}")
        check(bool(np.all((X >= 0) & (X <= 1))), "x0 codes must lie in [0, 1]")
        return X

    def check_problem(self, problem):
        """Check settings that depend on the problem before a run (override it, for
        example to check that the operators fit the variables). Raise ValueError."""

    def _run(self, problem, seed, callbacks, evaluator):
        self.problem = problem
        self.seed = seed
        # a StudioRng starts a fresh stream at position 0, so the same object repeats the run
        self.rng = StudioRng(seed.seed) if isinstance(seed, StudioRng) else np.random.default_rng(seed)
        self.evaluator = evaluator
        evaluator.rng = self.rng
        self._x0 = self._start_codes(problem)
        self.iter = 0
        self.pop = None
        self._hist = []
        self._stop_request = None
        self._t0 = time.perf_counter()
        stop_reason = None

        try:
            self.initialize()
            self._record()
            for cb in callbacks:
                getattr(cb, "on_start", lambda alg: None)(self)

            while True:
                stop_reason = self._stop_reason()
                if stop_reason:
                    break
                self.iter += 1
                nfe_before = self.nfe
                self.iterate()
                self._record()
                if self._stop_request:
                    stop_reason = self._stop_request
                    break
                if self.nfe == nfe_before:
                    # settings that create no new solutions (for example GA with pop_size=1)
                    stop_reason = "no_evaluations"
                    break
                if self.display and self.best is None:
                    print(f"Iteration {self.iter}: Front size = {len(self.front)}, NFE = {self.nfe}")
                elif self.display:
                    print(f"Iteration {self.iter}: Best Obj. Value = {self.best.obj_value:.6g}, "
                          f"NFE = {self.nfe}")
                if any([bool(cb(self)) for cb in callbacks]):
                    stop_reason = "callback"
                    break
        except StopRun as e:  # ended from outside (ask and tell), in the middle of an iteration
            if self.nfe == 0:
                raise
            self._record()
            stop_reason = e.reason

        result = self._result(stop_reason)
        for cb in callbacks:
            getattr(cb, "on_end", lambda alg, res: None)(self, result)
        return result

    def initialize(self):
        """Create and evaluate the first solutions. Every algorithm implements it."""
        raise NotImplementedError

    def iterate(self):
        """Run one iteration: create, evaluate and select new solutions. Every algorithm implements it."""
        raise NotImplementedError

    def request_stop(self, reason: str):
        """Stop the run after the current iteration, with ``reason`` as the stop reason."""
        self._stop_request = reason

    def _stop_reason(self):
        if self._stop_request:
            return self._stop_request
        if self.evaluator.stop_reason:
            return self.evaluator.stop_reason
        if self.iter_limit is not None and self.iter >= self.iter_limit:
            return "max_iter"
        if self.max_time is not None and time.perf_counter() - self._t0 >= self.max_time:
            return "max_time"
        return None

    def _record(self):
        b = self.best
        if b is None:  # several objectives: no best value, the smallest violation and the front size
            a = self.front
            self._hist.append((self.iter, self.nfe, np.nan, float(a.V.min()), time.perf_counter() - self._t0, len(a)))
            return
        self._hist.append((self.iter, self.nfe, b.F[0, 0], b.V[0], time.perf_counter() - self._t0))

    def _result(self, stop_reason):
        it, nfe, f, v, t, *size = (np.array(c) for c in zip(*self._hist, strict=True))
        ev = self.evaluator
        m = self.problem.n_obj
        trace_f = np.array(ev.trace_f) if m == 1 else np.array(ev.trace_f).reshape(-1, m)
        history = History(it, nfe, f, v, t, np.array(ev.trace_nfe), trace_f, np.array(ev.trace_v))
        best = best_feasible = front = None
        decode = self.problem.decode_one
        if m == 1:
            b = self.best
            best = Individual(b.X[0].copy(), decode(b.X[0]), float(b.F[0, 0]), float(b.V[0]))
            history.trace_feasible_nfe = np.array(ev.feasible_trace_nfe, dtype=int)
            history.trace_feasible_obj_value = np.array(ev.feasible_trace_f, dtype=float)
            b = ev.best_feasible
            if b is not None:
                best_feasible = Individual(b.X[0].copy(), decode(b.X[0]), float(b.F[0, 0]), float(b.V[0]))
        else:
            history.archive_size = size[0]
            history.trace_removed_nfe = np.array(ev.trace_removed, dtype=int)
            a = ev.archive
            # sorted by the objectives, the first one first, each as "smaller is better"
            order = np.lexsort((self.problem.comparator.sign * a.F)[:, ::-1].T)
            X = a.X[order].copy()
            front = Front(X, a.F[order].copy(), a.V[order].copy(), [decode(x) for x in X])
        evaluations = None
        if ev.log is not None:
            parts = ev.log or [(np.zeros((0, self.dim)), np.zeros((0, m)), np.zeros(0))]
            X, F, V = (np.concatenate([p[k] for p in parts]) for k in range(3))
            evaluations = Evaluations(np.arange(1, len(V) + 1), X, F.reshape(-1) if m == 1 else F, V)
        return Result(best=best, history=history, algorithm=self.short_name, params=self.params(),
                      problem=self.problem.name, seed=self.seed, nfe=self.nfe,
                      iterations=self.iter, run_time=float(t[-1]), stop_reason=stop_reason,
                      optimum=self.problem.optimum if m == 1 else None, extra=self.result_extra(),
                      front=front, best_feasible=best_feasible, evaluations=evaluations,
                      constraint_scale=None if ev.constraint_scale is None else np.array(ev.constraint_scale))

    def result_extra(self) -> dict:
        """Algorithm specific information to keep in ``Result.extra`` (override it)."""
        return {}

    # helpers for subclasses

    @property
    def nfe(self) -> int:
        return self.evaluator.nfe

    @property
    def best(self) -> Population:
        """Best solution found so far, as a Population of length 1 (None with several objectives)."""
        return self.evaluator.best

    @property
    def front(self) -> Population:
        """The archive of non-dominated solutions found so far (several objectives, else None)."""
        return self.evaluator.archive

    def dominates(self, a: Population, b: Population) -> np.ndarray:
        """Element-wise: does a dominate b? Broadcasts a length 1 population."""
        return self.problem.comparator.dominates(a.F, a.V, b.F, b.V)

    def nondominated_sort(self, pop: Population) -> np.ndarray:
        """Front of each solution, 0 for the non-dominated ones (Deb et al. 2002)."""
        return self.problem.comparator.nondominated_sort(pop.F, pop.V)

    def crowding_distance(self, pop: Population, ranks=None) -> np.ndarray:
        """Crowding distance of each solution within its front (Deb et al. 2002)."""
        return self.problem.comparator.crowding_distance(pop.F, ranks)

    @property
    def dim(self) -> int:
        return self.problem.code_size

    @property
    def constrained(self) -> bool:
        """True once the objective has returned constraint values (known after initialization)."""
        return self.evaluator.constrained

    def min_keys(self, pop: Population) -> np.ndarray:
        """Objective values turned into "smaller is better" (negated for maximization)."""
        return self.problem.comparator.sign * pop.F[:, 0]

    def evaluate(self, X) -> Population:
        """Evaluate codes (clipped to [0, 1]). Always returns as many rows as ``X``. With
        ``local_search``, some rows come back improved."""
        pop = self.evaluator(X)
        if self.local_search is not None and self.local_search_prob > 0:
            from .algorithms.sequence import improve  # the stage runner lives with Sequence

            improve(self, pop)
        return pop

    def random_population(self, n=None) -> Population:
        return self.evaluate(self.rng.random((self.pop_size if n is None else n, self.dim)))

    def initial_population(self, n=None) -> Population:
        """The first population: the ``x0`` rows, then random rows up to ``n`` (pop_size).
        Without x0 it draws exactly what ``random_population`` draws."""
        n = self.pop_size if n is None else n
        if self._x0 is None:
            return self.random_population(n)
        k = len(self._x0)
        check(k <= n, f"x0 has {k} solutions, more than the {n} of the initial population")
        return self.evaluate(np.vstack([self._x0, self.rng.random((n - k, self.dim))]))

    def better(self, a: Population, b: Population) -> np.ndarray:
        """Element-wise: is a strictly better than b? Broadcasts a length 1 population."""
        return self.problem.comparator.better(a.F, a.V, b.F, b.V)

    def no_worse(self, a: Population, b: Population) -> np.ndarray:
        """Element-wise: is a at least as good as b?"""
        return ~self.better(b, a)

    def argsort(self, pop: Population) -> np.ndarray:
        """Indices from best to worst (stable)."""
        return self.problem.comparator.argsort(pop.F, pop.V)

    def sort(self, pop: Population) -> Population:
        return pop[self.argsort(pop)]

    def argbest(self, pop: Population) -> int:
        return int(self.argsort(pop)[0])

    def ranks(self, pop: Population) -> np.ndarray:
        """0 for the best solution, ties share a rank."""
        return self.problem.comparator.ranks(pop.F, pop.V)

    def selection_probs(self, pop: Population, pressure=1.0) -> np.ndarray:
        """Selection probabilities from ranks: p is proportional to exp(-pressure * r),
        where r goes from 0 (best) to 1 (worst). Independent of the scale of the objective."""
        r = self.ranks(pop)
        r = r / max(len(pop) - 1, 1)
        p = np.exp(-pressure * r)
        return p / p.sum()
