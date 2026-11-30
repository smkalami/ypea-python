"""Ant System, Ant Colony System and MAX-MIN Ant System, and the construction they share.

ACO builds discrete solutions only, so these replace the sphere based checks of
test_algorithms.py: convergence on a tour and a knapsack, maximization and constraints, every
supported variable type, the budget, reproducibility, x0, StudioRng and ask and tell."""

import pickle

import numpy as np
import pytest
from test_ask_tell import drive, same

import ypea
from ypea.construction import Construction, pick

CLASSES = [ypea.AntSystem, ypea.AntColonySystem, ypea.MaxMinAntSystem]
IDS = ["AS", "ACS", "MMAS"]
VARIANTS = {
    "AS": lambda **k: ypea.AntSystem(**k),
    "EAS": lambda **k: ypea.AntSystem(elitist="n", **k),
    "AS_rank": lambda **k: ypea.AntSystem(rank=6, rho=0.1, **k),
    "ACS": lambda **k: ypea.AntColonySystem(**k),
    "MMAS": lambda **k: ypea.MaxMinAntSystem(**k),
    "MMAS-mixed": lambda **k: ypea.MaxMinAntSystem(schedule="mixed", restart_after=20, **k),
    "AS-position": lambda **k: ypea.AntSystem(pheromone="position", **k),
    "ACS-tour": lambda **k: ypea.AntColonySystem(tour=True, **k),
}


def tour12():
    p = ypea.problems.circle_tsp(12, seed=1)
    d = p.objective.distances
    with np.errstate(divide="ignore"):
        return p, {"tour": 1 / d}


def mixed_objective(s):
    groups = s.q if isinstance(s.q, list) else []
    return float(s.i.sum() + s.b.sum() + s.p[0] + s.s.sum() + s.bs.argmax() + len(groups[0]) + s.bp[0].sum()
                 + s.pp.sum() * 0 + 1)


@pytest.fixture
def discrete():
    return ypea.Problem([
        ypea.Integer("i", shape=2, lb=[0, 3], ub=[5, 4]),
        ypea.Binary("b", shape=3),
        ypea.Permutation("p", n=5),
        ypea.Selection("s", n=6, k=2),
        ypea.BinarySelection("bs", n=6, k=2),
        ypea.Partition("q", n=6, k=3),
        ypea.BinaryPartition("bp", n=4, k=2),
        ypea.Permutation("pp", n=3, count=2),
    ], mixed_objective, name="discrete")


def tour20():
    p = ypea.problems.random_tsp(20, seed=4)
    d = p.objective.distances
    return p, {"tour": 1 / (d + np.eye(len(d)))}


@pytest.mark.parametrize("name", sorted(set(VARIANTS) - {"AS-position"}))  # 1 / distance is a successor heuristic
def test_colonies_improve_on_the_greedy_tour(name):
    p, h = tour20()
    greedy = VARIANTS[name](heuristic=h, max_nfe=1).solve(p, seed=0).best.obj_value
    r = VARIANTS[name](heuristic=h, max_nfe=3000).solve(p, seed=0)
    assert r.best.obj_value < 0.95 * greedy and r.nfe == 3000


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_knapsack_maximization_with_constraints(name):
    # deposits use ranks here. The heuristic: the mean value to weight ratio for leaving an item
    # out, the item's own ratio for taking it
    p = ypea.problems.small_knapsack()
    ratio = p.objective.values / p.objective.weights.sum(axis=0)
    h = {"x": np.column_stack([np.full(len(ratio), ratio.mean()), ratio])}
    r = VARIANTS[name](heuristic=h, max_nfe=5000).solve(p, seed=0)
    assert r.best.feasible and r.best.obj_value >= 0.95 * p.optimum


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_every_supported_variable_type(name, discrete):
    r = VARIANTS[name](max_iter=3).solve(discrete, seed=0)
    s = r.best.solution
    assert sorted(s.p) == list(range(5)) and len(set(s.s)) == 2 and s.bs.sum() == 2
    assert 3 <= s.i[1] <= 4 and sorted(np.concatenate(s.q)) == list(range(6)) and (s.bp.sum(0) == 1).all()
    assert all(sorted(row) == [0, 1, 2] for row in s.pp)
    assert r.best.obj_value == discrete.objective(s)


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
@pytest.mark.parametrize("budget", [1, 7, 123])
def test_budget(cls, budget, discrete):
    assert cls(max_nfe=budget).solve(discrete, seed=0).nfe == budget


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_reproducible_picklable_and_studio_rng(cls):
    p, h = tour12()
    alg = cls(heuristic=h, max_iter=5)
    a = alg.solve(p, seed=11)
    b = pickle.loads(pickle.dumps(alg)).solve(p, seed=11)
    assert np.array_equal(a.history.trace_obj_value, b.history.trace_obj_value)
    assert alg.solve(p, seed=ypea.StudioRng(3)).nfe == a.nfe


@pytest.mark.parametrize("seed", [0, ypea.StudioRng(7)], ids=["numpy", "studio"])
@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_ask_tell_gives_the_same_result(cls, seed):
    p, h = tour12()
    alg = cls(heuristic=h, max_nfe=300)
    run = alg.ask_tell(p, seed=seed)
    drive(run, p.objective, vectorized=True)
    same(run.result(), alg.solve(p, seed=seed))


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_x0_is_evaluated_and_deposits(cls):
    p, h = tour12()
    best = cls(heuristic=h, max_nfe=3000).solve(p, seed=0)
    r = cls(x0=best, max_nfe=50, pop_size=5).solve(p, seed=1, keep_evaluations=True)
    assert r.best.obj_value == pytest.approx(p.optimum)
    assert np.isclose(r.evaluations.obj_values[1], p.optimum)  # after the greedy solution
    alg = cls(x0=best, max_nfe=2)  # the greedy solution and x0 only: the trails after initialize
    alg.solve(p, seed=1)
    idx = alg.cons.used(best.best.position)[0].ravel()
    others = np.delete(alg.tau[0].ravel(), idx)
    assert alg.tau[0].ravel()[idx].min() > np.median(others)


def test_ties_are_broken_at_random():
    p = ypea.problems.random_tsp(20, seed=5)
    r = ypea.AntColonySystem(max_iter=1, pop_size=200).solve(p, seed=0, keep_evaluations=True)
    first = np.argsort(r.evaluations.positions[1:], axis=1)[:, 0]
    assert np.bincount(first, minlength=20).max() < 30  # 200 ants, 20 items: no favored item
    with pytest.raises(ValueError, match="inf"):
        ypea.AntSystem(tau0=np.inf)
    ypea.MaxMinAntSystem(tau0=np.inf)


def test_real_variables_point_to_acor():
    p = ypea.Problem(ypea.Real("x", 3), lambda s: float(np.sum(s.x**2)))
    for cls in CLASSES:
        with pytest.raises(ValueError, match="ACOR"):
            cls().solve(p, seed=0)


def test_multi_objective_is_refused():
    p = ypea.Problem(ypea.Binary("b", 4), lambda s: s.b[:2].astype(float), n_obj=2)
    with pytest.raises(ValueError, match="scalarize"):
        ypea.AntSystem().solve(p, seed=0)


def test_settings_and_heuristics_are_checked():
    for cls, kw in [(ypea.AntSystem, {"rho": 0}), (ypea.AntSystem, {"elitist": 3, "rank": 6}),
                    (ypea.AntSystem, {"rank": 1}), (ypea.AntColonySystem, {"q0": 2}),
                    (ypea.MaxMinAntSystem, {"p_best": 1}), (ypea.MaxMinAntSystem, {"schedule": "all"}),
                    (ypea.AntSystem, {"pheromone": "edge"}), (ypea.AntSystem, {"tau0": -1}),
                    (ypea.AntSystem, {"heuristic": [1]})]:
        with pytest.raises(ValueError):
            cls(**kw)
    p, h = tour12()
    with pytest.raises(ValueError, match="unknown"):
        ypea.AntSystem(heuristic={"route": h["tour"]}).solve(p, seed=0)
    with pytest.raises(ValueError, match="shape"):
        ypea.AntSystem(heuristic={"tour": np.ones(5)}).solve(p, seed=0)
    with pytest.raises(ValueError, match="nonnegative"):
        ypea.AntSystem(heuristic={"tour": -np.ones((12, 12))}).solve(p, seed=0)


def test_deposits_switch_to_ranks_for_good():
    # positive values at first, then negative ones: trails move to rank units once
    calls = []

    def f(s):
        calls.append(1)
        return float(s.b.sum()) + 1 - (5 if len(calls) > 30 else 0)

    p = ypea.Problem(ypea.Binary("b", 6), f)
    alg = ypea.MaxMinAntSystem(max_iter=20)
    alg.solve(p, seed=0)
    assert alg.ranked and all(np.all(t <= 1 / alg.rho + 1e-12) for t in alg.tau)


def test_mmas_trails_stay_within_limits_and_restart():
    p, h = tour12()
    alg = ypea.MaxMinAntSystem(heuristic=h, restart_after=5, max_iter=60)
    r = alg.solve(p, seed=0)
    lo, hi = alg.limits()
    assert all(np.all((t >= lo - 1e-12) & (t <= hi + 1e-12)) for t in alg.tau)
    assert r.extra["restarts"] > 0


def test_non_finite_values_do_not_break_the_colony():
    p = ypea.Problem(ypea.Permutation("p", 6), lambda s: np.nan if s.p[0] == 0 else float(s.p[1]))
    for cls in CLASSES:
        r = cls(max_nfe=500).solve(p, seed=0)
        assert r.best.obj_value == 0


# construction

def test_pick_falls_back_to_allowed_choices():
    allowed = np.array([[True, False, True]] * 4)
    w = np.array([[0.0, 5.0, 0.0], [np.nan, 1.0, np.inf], [1e308, 1.0, 1e308], [0.0, 0.0, 2.0]])
    c = pick(w, allowed, np.array([0.99, 0.0, 0.99, 0.5]))
    assert allowed[np.arange(4), c].all() and c[1] == 2 and c[3] == 2
    assert (pick(w, allowed, np.zeros(4), np.ones(4, bool)) == [0, 2, 0, 2]).all()


@pytest.mark.parametrize("pheromone, tour", [("successor", False), ("successor", True), ("position", False)])
def test_used_matches_the_steps_of_the_build(discrete, pheromone, tour):
    cons = Construction(discrete, pheromone, tour)
    rng = np.random.default_rng(0)
    seen = [[] for _ in cons.parts]
    X = cons.build([rng.random(p.shape) for p in cons.parts], 7, rng,
                   on_step=lambda i, idx: seen[i].append(idx.reshape(7, -1)))
    for got, s, part in zip(cons.used(X), seen, cons.parts, strict=True):
        steps = np.concatenate(s, axis=1)
        assert np.array_equal(np.sort(got, axis=1), np.sort(steps, axis=1)), type(part).__name__
        assert got.max() < np.prod(part.shape)
    sols = discrete.decode(X)
    assert all(sorted(s.p) == list(range(5)) for s in sols)


def test_steps_and_choices():
    p = ypea.Problem([ypea.Permutation("p", 4), ypea.Integer("i", 2, lb=0, ub=2), ypea.Partition("q", 3, 2)],
                     lambda s: 0.0)
    cons = Construction(p)
    assert cons.steps == 4 + 2 + 3
    assert cons.choices == pytest.approx((4 * 2.5 + 2 * 3 + 3 * 2) / 9)
    assert ypea.AntSystem(max_iter=1).solve(p, seed=0).nfe == 1 + 9  # greedy, then m = 9 ants


def inverse_distance(problem):
    d = problem.objective.distances
    return {"tour": 1 / (d + np.eye(len(d)))}


def test_heuristic_function_runs_on_several_problems(tmp_path):
    probs = [ypea.problems.random_tsp(10, seed=1), ypea.problems.random_tsp(14, seed=2)]
    alg = ypea.MaxMinAntSystem(heuristic=inverse_distance, max_nfe=300)
    exp = ypea.experiment.Experiment({"MMAS": alg}, probs, runs=2, output=tmp_path)
    exp.run()
    again = ypea.experiment.Experiment({"MMAS": alg}, probs, runs=2, output=tmp_path)
    assert [t["key"] for t in again._tasks()] == [t["key"] for t in exp._tasks()]
    assert "test_aco.inverse_distance" in str(next(exp._tasks())["settings"]["params"]["heuristic"])
    with pytest.raises(ValueError, match="return None or a dict"):
        ypea.AntSystem(heuristic=lambda p: [1]).solve(probs[0], seed=0)


def test_every_algorithm_has_a_docstring():
    # the docs pages render the class docstrings, so an empty one leaves a page blank
    from ypea.algorithms import __all__ as names
    assert [n for n in names if not (getattr(ypea, n).__doc__ or "").strip()] == []
