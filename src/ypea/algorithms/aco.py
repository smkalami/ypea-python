"""Classic ant colony optimization: Ant System, Ant Colony System and MAX-MIN Ant System."""

from __future__ import annotations

import numpy as np

from ..algorithm import Algorithm, check, is_int, is_real
from ..construction import Construction


class AntColony(Algorithm):
    """Base class of the classic ant colony algorithms.

    Each iteration ``pop_size`` ants build solutions step by step (``ypea.construction``). A
    step picks a choice with probability proportional to tau^alpha eta^beta, where tau is the
    pheromone and eta the heuristic. Deposits are 1 / f when every value so far is positive
    and minimized without constraints, otherwise 1 / (1 + rank) among the colony and the best
    so far (the best is worth 1). A run that meets a nonpositive or non-finite value or a
    constraint switches to ranks for good, and the trails are rescaled to match.

    Parameters
    ----------
    pop_size : number of ants m. None (default) uses the number of choices one ant makes
        (cities for a tour, components for Integer, items for Partition, summed over the
        variables). ACS uses 10.
    alpha, beta : weights of pheromone and heuristic
    rho : evaporation rate
    heuristic : None (eta = 1) or a dict of variable name to an array of the variable's
        pheromone shape, for example ``{"tour": 1 / distances}``: (n, n) for the successor
        table of Permutation and Selection, (k, n) for the position table, (*shape, values)
        for Integer and Binary, (n,) for BinarySelection, (n, k) for Partition. Larger is
        better. A leading axis of ``count`` gives one array per row. It can also be a
        function of the problem that returns such a dict (or None), for one algorithm that
        runs on several problems, as in an experiment.
    pheromone : "successor" (default, item j right after item i, for tours and sequences)
        or "position" (item at position, for assignment and scheduling), for Permutation
        and Selection variables
    tour : False (default, a learned first item and open sequences) or True (closed tours:
        a random first item, the closing pair, and symmetric trails)
    order : "random" (default) or "fixed", the order in which an ant fills positions with
        ``pheromone="position"``
    tau0 : None (default, the start trail of each method from the greedy solution) or a
        positive number. MMAS also takes inf: every choice starts equal, then the trails are
        clamped to tau_max.

    The greedy solution (each step takes the largest heuristic) is evaluated once at the
    start. ``x0`` solutions are also evaluated, help set the start trail, and deposit once.
    Real and FixedSum variables are not supported (use ACOR).
    """

    auto_pop_size = True

    def __init__(self, *, alpha=1.0, beta=2.0, rho=0.1, heuristic=None, pheromone="successor", tour=False,
                 order="random", tau0=None, pop_size=None, **kwargs):
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.heuristic = heuristic
        self.pheromone = pheromone
        self.tour = tour
        self.order = order
        self.tau0 = tau0
        super().__init__(pop_size=pop_size, **kwargs)

    def validate(self):
        super().validate()
        check(is_real(self.alpha, 0), "alpha must be a nonnegative number")
        check(is_real(self.beta, 0), "beta must be a nonnegative number")
        check(is_real(self.rho, 0, 1) and self.rho > 0, "rho must be in (0, 1]")
        check(self.heuristic is None or isinstance(self.heuristic, dict) or callable(self.heuristic),
              "heuristic must be None, a dict of variable name to array, or a function of the problem")
        check(self.pheromone in ("successor", "position"), "pheromone must be 'successor' or 'position'")
        check(isinstance(self.tour, bool), "tour must be True or False")
        check(self.order in ("random", "fixed"), "order must be 'random' or 'fixed'")
        check(self.tau0 is None or (isinstance(self.tau0, (int, float)) and not isinstance(self.tau0, bool)
                                    and self.tau0 > 0), "tau0 must be None or a positive number")
        check(self.tau0 is None or np.isfinite(self.tau0) or isinstance(self, MaxMinAntSystem),
              "tau0 may be inf only for MaxMinAntSystem, which clamps it to tau_max")

    def _construction(self, problem):
        cons = Construction(problem, self.pheromone, self.tour, self.order, algorithm=self.short_name)
        h = self.heuristic(problem) if callable(self.heuristic) else self.heuristic
        check(h is None or isinstance(h, dict), "the heuristic function must return None or a dict")
        return cons, cons.heuristic(h)

    def check_problem(self, problem):
        self._construction(problem)  # raises for unsupported types and bad heuristics

    # setup and quality

    def initialize(self):
        self.cons, eta = self._construction(self.problem)
        self.eta = [e ** self.beta for e in eta]
        self.m = self.pop_size or self.cons.steps
        start = self.evaluate(self.cons.build(self.eta, 1, self.rng, q0=1.0))
        seed = None
        if self._x0 is not None:
            seed = self.evaluate(self._x0)
            start = start.concat(start, seed)
        valid = self._valid(start)
        self.ranked = bool(self.constrained or np.any(self._keys(start)[valid] <= 0)
                           or not np.all(np.isfinite(start.F[np.isfinite(start.V)])))
        self.ref = self.quality(start).max()  # quality of the better of the greedy solution and x0
        if not self.ref > 0:
            self.ranked, self.ref = True, 1.0
        self.t0 = self.start_trail(self.ref) if self.tau0 is None else float(self.tau0)
        self.tau = [np.full(e.shape, self.t0) for e in self.eta]
        if seed is not None:
            self.deposit(seed, self.quality(seed))
        self.pop = start

    def _keys(self, pop):
        return self.min_keys(pop)

    @staticmethod
    def _valid(pop):
        return np.isfinite(pop.V) & np.all(np.isfinite(pop.F), axis=1)

    def quality(self, pop):
        """Deposit quality of each row: 1 / f, or 1 / (1 + rank) among the rows and the best so
        far. 0 for rows with non-finite values or past the budget."""
        valid = self._valid(pop)
        k = self._keys(pop)
        if not self.ranked and (self.constrained or np.any(k[valid] <= 0)
                                or not np.all(valid | ~np.isfinite(pop.V))):
            self.ranked = True
            for t in getattr(self, "tau", []):
                t /= self.ref  # 1 / f units to rank units, where the reference is worth 1
            if hasattr(self, "t0") and self.tau0 is None:
                self.t0 /= self.ref
            self.ref = 1.0
        if self.ranked:
            best = self.best
            both = pop.concat(pop, best) if best is not None else pop
            q = 1.0 / (1.0 + self.ranks(both)[:len(pop)])
        else:
            with np.errstate(divide="ignore"):
                q = 1.0 / k
        return np.where(valid, q, 0.0)

    def best_quality(self):
        return float(self.quality(self.best)[0])

    # trails

    def weights(self):
        with np.errstate(invalid="ignore", over="ignore"):  # 0 * inf: an unreachable choice, pick ignores it
            return self._weights()

    def _weights(self):
        if self.alpha == 1:
            return [t * e for t, e in zip(self.tau, self.eta, strict=True)]
        return [t ** self.alpha * e for t, e in zip(self.tau, self.eta, strict=True)]

    def deposit(self, pop, amounts):
        amounts = np.asarray(amounts, dtype=float)
        for t, idx in zip(self.tau, self.cons.used(pop.X), strict=True):
            np.add.at(t.reshape(-1), idx.reshape(len(idx), -1), amounts[:, None])

    def evaporate(self):
        for t in self.tau:
            t *= 1 - self.rho

    def colony(self, q0=0.0, on_step=None):
        return self.evaluate(self.cons.build(self.weights(), self.m, self.rng, q0, on_step))


class AntSystem(AntColony):
    """Ant System (AS), with the elitist (EAS) and rank-based (AS_rank) variants.

    Every ant deposits Q / f on its choices after evaporation. ``elitist=e`` adds e Q / f_best
    on the best so far solution (EAS), and ``rank=w`` lets only the w - 1 best ants of the
    colony deposit, weighted w - r by their rank r, plus w on the best so far (AS_rank). The
    start trail is m / f_nn, (e + m) / (rho f_nn) or w (w - 1) / (2 rho f_nn) (Box 3.1 of
    the book), where f_nn is the value of the greedy solution.

    Parameters
    ----------
    beta : heuristic weight (default 5, the best value of the 1996 paper)
    rho : evaporation rate (default 0.5)
    elitist : None (default), an int e, or "n" (e = the number of choices per ant, the book)
    rank : None (default) or an int w >= 2 (the book uses w = 6 with rho 0.1)
    deposit_scale : Q (default 1, the book. The 1996 paper used 100 with a small constant
        tau0)

    References: M. Dorigo, V. Maniezzo and A. Colorni, "Ant System: optimization by a colony
    of cooperating agents", IEEE Transactions on Systems, Man, and Cybernetics B 26(1), 1996,
    29 to 41. M. Dorigo and T. Stützle, "Ant Colony Optimization", MIT Press, 2004, Chapter 3.
    """

    name = "Ant System"
    short_name = "AS"

    def __init__(self, *, beta=5.0, rho=0.5, elitist=None, rank=None, deposit_scale=1.0, **kwargs):
        self.elitist = elitist
        self.rank = rank
        self.deposit_scale = deposit_scale
        super().__init__(beta=beta, rho=rho, **kwargs)

    def validate(self):
        super().validate()
        check(self.elitist is None or self.elitist == "n" or is_int(self.elitist, 1),
              "elitist must be None, a positive int or 'n'")
        check(self.rank is None or is_int(self.rank, 2), "rank must be None or an int >= 2")
        check(self.elitist is None or self.rank is None, "use elitist or rank, not both")
        check(is_real(self.deposit_scale, 0) and self.deposit_scale > 0, "deposit_scale must be positive")

    def _e(self):
        return self.cons.steps if self.elitist == "n" else self.elitist

    def start_trail(self, q):
        if self.rank is not None:
            t = 0.5 * self.rank * (self.rank - 1) * q / self.rho
        elif self.elitist is not None:
            t = (self._e() + self.m) * q / self.rho
        else:
            t = self.m * q
        return self.deposit_scale * t

    def iterate(self):
        pop = self.colony()
        q = self.deposit_scale * self.quality(pop)
        qb = self.deposit_scale * self.best_quality()
        self.evaporate()
        if self.rank is not None:
            top = self.argsort(pop)[:self.rank - 1]
            self.deposit(pop[top], (self.rank - 1 - np.arange(len(top))) * q[top])
            self.deposit(self.best, [self.rank * qb])
        else:
            self.deposit(pop, q)
            if self.elitist is not None:
                self.deposit(self.best, [self._e() * qb])
        self.pop = pop


class AntColonySystem(AntColony):
    """Ant Colony System (ACS).

    Each step takes the best choice (largest tau eta^beta) with probability q0, otherwise it
    draws one as AS does. After each step the ants, moving in parallel, pull the trail of the
    choice they made toward tau0 (local rate xi). After each colony only the choices of the
    best so far solution are updated: tau = (1 - rho) tau + rho / f_best. tau0 = 1 / (n f_nn),
    with n the number of choices per ant.

    Parameters
    ----------
    pop_size : ants (default 10)
    beta : heuristic weight (default 2)
    rho : global evaporation rate (default 0.1)
    xi : local evaporation rate (default 0.1)
    q0 : probability of the best choice (default 0.9)

    References: M. Dorigo and L. M. Gambardella, "Ant colony system: a cooperative learning
    approach to the traveling salesman problem", IEEE Transactions on Evolutionary
    Computation 1(1), 1997, 53 to 66. M. Dorigo and T. Stützle, "Ant Colony Optimization", MIT Press, 2004, Chapter 3.
    """

    name = "Ant Colony System"
    short_name = "ACS"

    def __init__(self, *, beta=2.0, rho=0.1, xi=0.1, q0=0.9, pop_size=10, **kwargs):
        self.xi = xi
        self.q0 = q0
        super().__init__(beta=beta, rho=rho, pop_size=pop_size, **kwargs)

    def validate(self):
        super().validate()
        check(is_real(self.xi, 0, 1), "xi must be in [0, 1]")
        check(is_real(self.q0, 0, 1), "q0 must be in [0, 1]")

    def start_trail(self, q):
        return q / self.cons.steps

    def iterate(self):
        w = self.weights()

        def local(i, idx):
            t, wi = self.tau[i].reshape(-1), w[i].reshape(-1)
            t[idx] = (1 - self.xi) * t[idx] + self.xi * self.t0
            wi[idx] = t[idx] ** self.alpha * self.eta[i].reshape(-1)[idx]

        pop = self.evaluate(self.cons.build(w, self.m, self.rng, self.q0, local if self.xi > 0 else None))
        self.quality(pop)  # may switch to ranks
        qb = self.best_quality()
        for t, idx in zip(self.tau, self.cons.used(self.best.X), strict=True):
            t = t.reshape(-1)
            t[idx] = (1 - self.rho) * t[idx] + self.rho * qb
        self.pop = pop


class MaxMinAntSystem(AntColony):
    """MAX-MIN Ant System (MMAS).

    Only one solution deposits after each colony: the iteration best, or the best so far as
    ``schedule`` says. Trails stay within [tau_min, tau_max], where tau_max = 1 / (rho f_best)
    and tau_min = tau_max (1 - p^(1/n)) / ((avg - 1) p^(1/n)), with p = ``p_best``, n the
    number of choices per ant and avg the mean number of options per choice. Trails start at
    1 / (rho f_nn) and are reset to tau_max after ``restart_after`` iterations without a
    better solution.

    Parameters
    ----------
    beta : heuristic weight (default 2)
    rho : evaporation rate (default 0.02)
    p_best : probability that a converged colony builds the best solution (default 0.05)
    schedule : "iteration" (default), "best", or "mixed" (iteration best for the first 25
        iterations, then the best so far every 5, 3 and 2 iterations up to 75, 125 and 250,
        and every iteration after that, Eq. 3.20 of the book)
    restart_after : iterations without improvement before the trails are reset (default
        250), or None

    References: T. Stützle and H. H. Hoos, "MAX-MIN Ant System", Future Generation Computer
    Systems 16(8), 2000, 889 to 914. M. Dorigo and T. Stützle, "Ant Colony Optimization", MIT Press, 2004, Chapter 3.
    """

    name = "MAX-MIN Ant System"
    short_name = "MMAS"

    def __init__(self, *, beta=2.0, rho=0.02, p_best=0.05, schedule="iteration", restart_after=250, **kwargs):
        self.p_best = p_best
        self.schedule = schedule
        self.restart_after = restart_after
        super().__init__(beta=beta, rho=rho, **kwargs)

    def validate(self):
        super().validate()
        check(is_real(self.p_best, 0, 1) and 0 < self.p_best < 1, "p_best must be in (0, 1)")
        check(self.schedule in ("iteration", "best", "mixed"), "schedule must be 'iteration', 'best' or 'mixed'")
        check(self.restart_after is None or is_int(self.restart_after, 1),
              "restart_after must be None or a positive int")

    def start_trail(self, q):
        return q / self.rho

    def initialize(self):
        super().initialize()
        self.restarts = self.stall = 0

    def result_extra(self):
        return {"restarts": self.restarts}

    def limits(self):
        tau_max = self.best_quality() / self.rho
        n, avg = self.cons.steps, self.cons.choices
        pn = self.p_best ** (1 / n)
        tau_min = tau_max * (1 - pn) / ((avg - 1) * pn) if avg > 1 else tau_max
        return min(tau_min, tau_max), tau_max

    def _use_best(self):
        if self.schedule != "mixed":
            return self.schedule == "best"
        i = self.iter
        every = next((f for limit, f in ((25, 0), (75, 5), (125, 3), (250, 2)) if i <= limit), 1)
        return every > 0 and i % every == 0

    def iterate(self):
        before = self.best.copy()  # the evaluation below updates the best
        pop = self.colony()
        q = self.quality(pop)
        self.evaporate()
        if self._use_best():
            self.deposit(self.best, [self.best_quality()])
        else:
            i = self.argbest(pop)
            self.deposit(pop[i:i + 1], [q[i]])
        lo, hi = self.limits()
        for t in self.tau:
            np.clip(t, lo, hi, out=t)
        self.stall = 0 if self.better(self.best, before)[0] else self.stall + 1
        if self.restart_after is not None and self.stall >= self.restart_after:
            for t in self.tau:
                t.fill(hi)
            self.restarts += 1
            self.stall = 0
        self.pop = pop
