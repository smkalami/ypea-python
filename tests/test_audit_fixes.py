"""Rules fixed after the paper audit of the key algorithms."""

import numpy as np
import pytest

import ypea
from ypea.comparison import Comparator


def test_constant_objective_protects_no_solution():
    d = Comparator(["min"] * 3).crowding_distance(np.array([[1, 2, 5], [0, 3, 5], [3, 0, 5], [2, 1, 5]], float))
    assert d.tolist() == pytest.approx([4 / 3, np.inf, np.inf, 4 / 3])


def test_cmaes_with_mu_half_lambda_is_the_default():
    p = ypea.Problem(ypea.Real("x", 3, -5, 5), lambda s: float(np.sum(s.x**2)))
    lam = 7  # odd, so lambda // 2 differs from (lambda + 1) / 2 - 1/2
    a = ypea.CMAES(pop_size=lam, max_nfe=700).solve(p, seed=1)
    b = ypea.CMAES(pop_size=lam, mu=lam // 2, max_nfe=700).solve(p, seed=1)
    assert a.best.obj_value == b.best.obj_value


def test_jade_keeps_the_parent_on_ties_and_shade_takes_the_trial():
    # a flat function: every trial ties with its parent
    p = ypea.Problem(ypea.Real("x", 4, -1, 1), lambda s: 0.0)
    seen = {}
    for cls in (ypea.JADE, ypea.SHADE):
        start = []
        cls(pop_size=10, max_iter=2).solve(p, seed=0, callbacks=[lambda a, start=start: start.append(a.pop.X.copy())])
        seen[cls] = np.array_equal(start[0], start[-1])
    assert seen[ypea.JADE] and not seen[ypea.SHADE]


def test_pbest_and_ga_counts_round_halves_up():
    assert int(np.floor(0.11 * 150 + 0.5)) == 17  # Tanabe's round(p N), numpy's round gives 16
    p = ypea.Problem(ypea.Real("x", 2, -1, 1), lambda s: float(np.sum(s.x**2)))
    ga = ypea.GA(pop_size=15, max_iter=1)  # 0.7 * 15 / 2 = 5.25 and 0.3 * 15 = 4.5
    r = ga.solve(p, seed=0)
    assert r.nfe == 15 + 10 + 5


def test_a_finite_trial_beating_a_non_finite_parent_gets_weight():
    from ypea.algorithms.adaptive_de import SHADE
    from ypea.population import Population

    alg = SHADE()
    alg.problem = ypea.Problem(ypea.Real("x", 1, 0, 1), lambda s: 0.0)
    old = Population(np.zeros((3, 1)), np.array([[np.inf], [3.0], [2.0]]), np.zeros(3))
    new = Population(np.zeros((3, 1)), np.array([[1.0], [1.0], [1.0]]), np.zeros(3))
    w = alg._weights(old, new)
    assert w.tolist() == pytest.approx([2 / 5, 2 / 5, 1 / 5])


def test_mopso_repository_spreads_over_a_three_objective_front():
    from ypea import benchmarks as B

    alg = ypea.MOPSO(max_nfe=6000)
    alg.solve(B.multi_problem("dtlz2", front_points=200), seed=1)
    F = alg.repository.F
    assert F[:, 0].min() < 0.2 and F[:, 1].min() < 0.2 and F[:, 2].min() < 0.2  # tied cubes kept one end only


def test_nsga3_normalization_ignores_infeasible_rows():
    from ypea.algorithms.nsga import normalize

    f = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [-50.0, -50.0]])
    feasible = np.array([True, True, True, False])
    _, ideal, _, _ = normalize(f, feasible=feasible)
    assert ideal.tolist() == [0.0, 0.0]
    _, ideal, _, _ = normalize(f, feasible=np.zeros(4, bool))  # none feasible: all rows
    assert ideal.tolist() == [-50.0, -50.0]


def test_nelder_mead_trial_points_lie_on_the_line_through_the_worst_vertex():
    # near a bound the reflection is clipped, but expansion and contractions still follow c + t (c - x_worst)
    class Logged(ypea.NelderMead):
        def evaluate(self, X):
            self.calls.append(np.array(X, float).reshape(-1, self.dim))
            return super().evaluate(X)

        def iterate(self):
            pop = self.sort(self.pop)
            self.snaps.append((pop.X[:-1].mean(axis=0), pop.X[-1].copy(), len(self.calls)))
            super().iterate()

    p = ypea.Problem(ypea.Real("x", 2, 0, 1), lambda s: float(-s.x[0] - 0.1 * s.x[1]))
    alg = Logged(max_nfe=200)
    alg.calls, alg.snaps = [], []
    alg.solve(p, seed=0)
    checked = 0
    ends = [k for _, _, k in alg.snaps[1:]] + [len(alg.calls)]
    for (c, x, k), end in zip(alg.snaps, ends, strict=True):
        if k + 1 < end and len(alg.calls[k + 1]) == 1:  # a second trial point in the same iteration
            t = [c + a * (c - x) for a in (2.0, 0.5, -0.5)]
            assert any(np.allclose(alg.calls[k + 1][0], q) for q in t)
            checked += 1
    assert checked > 5


def test_pooled_sa_can_place_several_candidates_from_one_solution():
    # one solution at the optimum and nine at a corner: the pool gives most candidates to the good one
    class Start(ypea.SA):
        def random_population(self, n=None):
            X = np.zeros((self.pop_size, self.dim))
            X[0] = 0.5
            return self.evaluate(X)

    p = ypea.Problem(ypea.Real("x", 2, -10, 10), lambda s: float(np.sum(s.x**2)))
    near = {}
    for sel in ("chain", "pool"):
        alg = Start(selection=sel, pop_size=10, move_count=5, max_sub_iter=1, max_iter=1,
                    initial_temp=1e-9, final_temp=1e-9, mutation_step_size=0.02)
        r = alg.solve(p, seed=0)
        assert r.nfe == 10 + 50
        near[sel] = int(np.sum(np.abs(alg.pop.X - 0.5).max(axis=1) < 0.2))
    assert near["chain"] == 1 and near["pool"] >= 5
    with pytest.raises(ValueError, match="selection"):
        ypea.SA(selection="best").solve(p, seed=0)
    a = ypea.SA(pop_size=1, move_count=1, max_nfe=300).solve(p, seed=3)
    b = ypea.SA(pop_size=1, move_count=1, max_nfe=300, selection="pool").solve(p, seed=3)
    assert a.best.obj_value == b.best.obj_value  # N = M = 1: both are classic SA
