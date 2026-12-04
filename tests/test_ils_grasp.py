"""Specific checks of ILS and GRASP (ILS also runs the shared checks in test_algorithms.py)."""

import pickle

import numpy as np
import pytest
from test_ask_tell import drive, same

import ypea


def inverse_distance(problem):
    d = problem.objective.distances
    return {"tour": 1 / (d + np.eye(len(d)))}


@pytest.mark.parametrize("kw", [{}, {"perturbation": "double_bridge"}, {"acceptance": "better"},
                                {"acceptance": "random_walk"}, {"acceptance": "lsmc"},
                                {"acceptance": "restart", "restart_after": 2}])
def test_ils_on_a_tour(kw):
    p = ypea.problems.circle_tsp(14, seed=1)
    r = ypea.ILS(max_nfe=6000, **kw).solve(p, seed=0)
    assert r.nfe == 6000 and r.best.obj_value < 1.1 * p.optimum


def test_double_bridge_keeps_a_permutation_and_moves_three_edges():
    p = ypea.problems.random_tsp(12, seed=1)
    alg = ypea.ILS(perturbation="double_bridge", max_iter=1)
    alg.solve(p, seed=0)
    code = alg.pop.X[0]
    new = alg.perturb(code)
    a, b = np.argsort(code, kind="stable"), np.argsort(new, kind="stable")
    assert sorted(b) == list(range(12))
    edges = lambda t: {frozenset(e) for e in zip(t, np.roll(t, -1), strict=True)}  # noqa: E731
    assert len(edges(a) - edges(b)) <= 3
    with pytest.raises(ValueError, match="double_bridge"):
        ypea.ILS(perturbation="double_bridge").solve(ypea.Problem(ypea.Binary("b", 5), lambda s: 0.0), seed=0)


def test_ils_restarts_after_stalling():
    p = ypea.problems.circle_tsp(10, seed=1)
    r = ypea.ILS(restart_after=2, max_nfe=4000).solve(p, seed=0)
    assert r.extra["restarts"] > 0


@pytest.mark.parametrize("alpha", [None, 0.0, 0.3, 1.0])
def test_grasp_on_a_tour(alpha):
    p = ypea.problems.random_tsp(20, seed=4)
    r = ypea.GRASP(heuristic=inverse_distance, alpha=alpha, max_nfe=4000).solve(p, seed=0)
    hc = ypea.HillClimbing(max_nfe=4000).solve(p, seed=0)
    assert r.nfe == 4000 and r.best.obj_value <= 1.05 * hc.best.obj_value


def test_greedy_grasp_builds_the_greedy_tour():
    p = ypea.problems.random_tsp(15, seed=2)
    h = inverse_distance(p)
    first = ypea.GRASP(heuristic=h, alpha=0.0, max_nfe=1).solve(p, seed=0, keep_evaluations=True)
    greedy = ypea.MaxMinAntSystem(heuristic=h, max_nfe=1).solve(p, seed=0)
    assert first.evaluations.obj_values[0] == greedy.best.obj_value  # both start from the nearest neighbor


def test_rcl_limits_the_choices():
    from ypea.construction import pick
    w = np.array([[1.0, 0.5, 0.2, 0.9]] * 400)
    allowed = np.ones_like(w, bool)
    rng = np.random.default_rng(0)
    c = pick(w, allowed, rng.random(400), rcl=0.25)  # threshold 1 - 0.25 * 0.8 = 0.8
    assert set(c) == {0, 3}
    assert set(pick(w, allowed, rng.random(400), rcl=0.0)) == {0}
    assert set(pick(w, allowed, rng.random(400), rcl=1.0)) == {0, 1, 2, 3}


def test_grasp_types_x0_and_errors(discrete_problem=None):
    p = ypea.Problem([ypea.Permutation("p", 5), ypea.Integer("i", 3, lb=0, ub=4), ypea.Partition("q", 4, 2)],
                     lambda s: float(s.p[0] + s.i.sum() + len(s.q[0])))
    r = ypea.GRASP(max_nfe=500).solve(p, seed=0)
    assert r.best.obj_value == 0 and r.nfe == 500
    x0 = {"p": np.array([0, 1, 2, 3, 4]), "i": np.zeros(3, int), "q": [np.array([], int), np.arange(4)]}
    r = ypea.GRASP(x0=x0, max_nfe=50).solve(p, seed=0, keep_evaluations=True)
    assert r.evaluations.obj_values[0] == 0
    with pytest.raises(ValueError, match="ACOR"):
        ypea.GRASP().solve(ypea.Problem(ypea.Real("x", 2), lambda s: 0.0), seed=0)
    for kw in [{"alpha": 2}, {"improvement": "all"}, {"heuristic": [1]}]:
        with pytest.raises(ValueError):
            ypea.GRASP(**kw)


@pytest.mark.parametrize("seed", [0, ypea.StudioRng(7)], ids=["numpy", "studio"])
@pytest.mark.parametrize("make", [lambda: ypea.GRASP(heuristic=inverse_distance, max_nfe=400),
                                  lambda: ypea.ILS(perturbation="double_bridge", max_nfe=400)], ids=["GRASP", "ILS"])
def test_ask_tell_and_pickle(make, seed):
    p = ypea.problems.random_tsp(10, seed=3)
    alg = make()
    run = alg.ask_tell(p, seed=seed)
    drive(run, p.objective, vectorized=True)
    same(run.result(), alg.solve(p, seed=seed))
    again = pickle.loads(pickle.dumps(alg)).solve(p, seed=seed)
    assert again.best.obj_value == run.result().best.obj_value
