"""The x0 setting: starting solutions for every algorithm."""

import numpy as np
import pytest
from problems import sphere_obj
from test_algorithms import NAMES, make

import ypea

MULTI = ["NSGAII", "NSGAIII", "SPEA2", "MOEAD", "MOPSO"]


def first_rows(r, k):
    return r.evaluations.positions[:k]


@pytest.mark.parametrize("name", NAMES)
def test_x0_is_evaluated_first(name, sphere10):
    x0 = np.full(sphere10.code_size, 0.5)  # the optimum of sphere10
    r = make(name, x0=x0, max_iter=None, max_nfe=200).solve(sphere10, seed=0, keep_evaluations=True)
    assert np.array_equal(first_rows(r, 1)[0], x0)
    assert r.history.trace_obj_value[0] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("name", MULTI)
def test_x0_multi_objective(name):
    p = ypea.Problem(ypea.Real("x", shape=5), lambda s: ypea.benchmarks.zdt1(s.x), n_obj=2, vectorized=True)
    x0 = np.linspace(0, 1, 2 * p.code_size).reshape(2, -1)
    r = getattr(ypea, name)(pop_size=20, max_iter=2, x0=x0).solve(p, seed=0, keep_evaluations=True)
    assert np.array_equal(first_rows(r, 2), x0)
    again = getattr(ypea, name)(pop_size=20, max_iter=2, x0=r).solve(p, seed=0, keep_evaluations=True)
    assert np.array_equal(first_rows(again, len(r.front)), r.front.positions)


def test_x0_forms(sphere10):
    ga = ypea.GA(pop_size=10, max_iter=1)
    r = ga.solve(sphere10, seed=0)
    sol = {"x": np.zeros(10)}
    code = sphere10.encode(sol)
    for x0, rows in [(r, [r.best.position]), (r.best, [r.best.position]), (r.best.solution, [r.best.position]),
                     (sol, [code]), ([sol, r.best], [code, r.best.position]), ([code, code], [code, code])]:
        out = ypea.GA(pop_size=10, max_iter=1, x0=x0).solve(sphere10, seed=1, keep_evaluations=True)
        assert np.allclose(first_rows(out, len(rows)), rows)


def test_x0_none_draws_the_same(sphere10):
    a = ypea.DE(pop_size=10, max_iter=3).solve(sphere10, seed=4)
    b = ypea.DE(pop_size=10, max_iter=3, x0=None).solve(sphere10, seed=4)
    assert np.array_equal(a.history.trace_obj_value, b.history.trace_obj_value)


def test_x0_errors(sphere10):
    d = sphere10.code_size
    for x0, msg in [(np.zeros(d + 1), "length"), (np.full(d, 2.0), r"\[0, 1\]"), ({"y": 1}, "fit"),
                    (np.zeros((11, d)), "more than")]:
        with pytest.raises(ValueError, match=msg):
            ypea.GA(pop_size=10, max_iter=1, x0=x0).solve(sphere10, seed=0)
    with pytest.raises(ValueError, match="one solution"):
        ypea.CMAES(max_iter=1, x0=np.zeros((2, d))).solve(sphere10, seed=0)


def test_x0_restarts_stay_random():
    p = ypea.Problem(ypea.Real("x", 2, -1, 1), sphere_obj)
    r = ypea.NelderMead(x0=[0.5, 0.5], restart_tol=1e-3, max_nfe=2000).solve(p, seed=0)
    assert r.extra["restarts"] > 0 and r.best.obj_value == 0
