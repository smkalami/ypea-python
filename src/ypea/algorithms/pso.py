"""Particle Swarm Optimization (PSO)."""

from __future__ import annotations

import numpy as np

from ..algorithm import Algorithm, check, is_real


class PSO(Algorithm):
    """Particle Swarm Optimization with inertia weight (global best topology).

    Each particle moves by its velocity, which is pulled toward the particle's own best
    position and toward the best position of the swarm. A particle that leaves [0, 1] is
    clipped and the velocity components that left are reversed. The defaults, w from 0.9 to
    0.4 with ``max_velocity=0.15``, were chosen on benchmark tests. On random-key
    combinatorial problems (TSP or knapsack in the encoded space) use ``w=1, w_damp=0.99,
    w_final=None, max_velocity=None``.

    Parameters
    ----------
    w : inertia weight at the start (default 0.9)
    w_damp : the inertia weight is multiplied by this after every iteration, used only when
        ``w_final`` is None
    c1 : personal acceleration coefficient
    c2 : global acceleration coefficient
    w_final : if given, the inertia weight falls linearly from ``w`` to ``w_final`` over the
        run (by the share of the run used, ``progress()``), and ``w_damp`` is ignored. The
        default is 0.4, the common 0.9 to 0.4 schedule from the later work of Shi and
        Eberhart. None damps w by ``w_damp`` instead.
    max_velocity : if given, each velocity component is clamped to [-max_velocity,
        max_velocity] in code units (the search space is [0, 1], so 0.15 is 15% of the
        range). The default is 0.15. None gives no clamping.

    References: J. Kennedy and R. Eberhart, "Particle swarm optimization", Proceedings of
    the IEEE International Conference on Neural Networks (ICNN), 1995. Y. Shi and
    R. Eberhart, "A modified particle swarm optimizer", IEEE World Congress on
    Computational Intelligence (WCCI), 1998. M. Clerc and J. Kennedy, "The particle swarm:
    explosion, stability, and convergence in a multidimensional complex space", IEEE
    Transactions on Evolutionary Computation 6(1), 2002, 58 to 73.
    """

    name = "Particle Swarm Optimization"
    short_name = "PSO"
    renamed = {"wdamp": ("w_damp", None)}

    def __init__(self, *, w=0.9, w_damp=0.99, c1=2.0, c2=2.0, w_final=0.4, max_velocity=0.15, **kwargs):
        self.w, self.w_damp, self.c1, self.c2 = w, w_damp, c1, c2
        self.w_final, self.max_velocity = w_final, max_velocity
        super().__init__(**kwargs)

    def validate(self):
        super().validate()
        check(is_real(self.w, 0), "w must be nonnegative")
        check(is_real(self.w_damp, 0, 1) and self.w_damp > 0, "w_damp must be in (0, 1]")
        check(is_real(self.c1, 0) and is_real(self.c2, 0), "c1 and c2 must be nonnegative")
        check(self.w_final is None or is_real(self.w_final, 0), "w_final must be nonnegative or None")
        check(self.max_velocity is None or (is_real(self.max_velocity, 0) and self.max_velocity > 0),
              "max_velocity must be positive or None")

    def use_constriction_coeffs(self, phi1=2.05, phi2=2.05):
        """Set w, c1 and c2 to the Type 1'' constriction of Clerc and Kennedy (2002), kappa = 1.

        chi = 2 / (phi - 2 + sqrt(phi^2 - 4 phi)) with phi = phi1 + phi2 (about 0.7298 for
        4.1), w = chi, c1 = chi phi1, c2 = chi phi2, w_damp = 1, and no ``w_final`` or
        ``max_velocity``. If phi1 + phi2 is below 4, both are scaled up so their sum is 4
        (the paper keeps phi and uses chi = kappa)."""
        check(is_real(phi1, 0) and is_real(phi2, 0) and phi1 + phi2 > 0, "phi1 and phi2 must be nonnegative "
              "with a positive sum")
        phi = phi1 + phi2
        if phi < 4:
            phi1, phi2, phi = 4 * phi1 / phi, 4 * phi2 / phi, 4.0
        chi = float(2 / (phi - 2 + np.sqrt(phi**2 - 4 * phi)))
        self.w, self.w_damp, self.c1, self.c2 = chi, 1.0, chi * phi1, chi * phi2
        self.w_final, self.max_velocity = None, None  # a constant w and no limit, as in the paper
        return self

    def initialize(self):
        self.pop = self.initial_population()
        self.velocity = np.zeros_like(self.pop.X)
        self.pbest = self.pop.copy()
        self._w = self.w

    def iterate(self):
        X, V = self.pop.X, self.velocity
        if self.w_final is not None:
            self._w = self.w + (self.w_final - self.w) * self.progress()
        r1, r2 = self.rng.random((2, *X.shape))
        V = self._w * V + self.c1 * r1 * (self.pbest.X - X) + self.c2 * r2 * (self.best.X - X)
        if self.max_velocity is not None:
            V = np.clip(V, -self.max_velocity, self.max_velocity)
        X = X + V
        out = (X < 0) | (X > 1)
        V[out] = -V[out]
        self.velocity = V
        self.pop = self.evaluate(X)
        self.pbest.replace(self.better(self.pop, self.pbest), self.pop)
        if self.w_final is None:
            self._w *= self.w_damp
