"""The memetic hook: local_search= on the population algorithms."""

import pickle

import numpy as np
import pytest
from problems import sphere_obj
from test_ask_tell import drive, same

import ypea


def test_off_by_default_and_draws_nothing(sphere10):
    a = ypea.GA(max_nfe=2000).solve(sphere10, seed=3)
    b = ypea.GA(max_nfe=2000, local_search=None, local_search_prob=0.5).solve(sphere10, seed=3)
    assert np.array_equal(a.history.trace_obj_value, b.history.trace_obj_value)


@pytest.mark.parametrize("cls", [ypea.GA, ypea.DE, ypea.PSO, ypea.CMAES, ypea.ABC, ypea.AntSystem, ypea.NelderMead])
def test_every_population_algorithm_takes_it_within_the_budget(cls):
    p = ypea.problems.random_tsp(15, seed=1)
    ls = ypea.HillClimbing(moves={ypea.Permutation: ("inversion",)}, restart=False)
    r = cls(local_search=ls, local_search_prob=0.5, local_search_nfe=60, max_nfe=3000).solve(p, seed=0)
    assert r.nfe == 3000


def test_memetic_ga_beats_plain_ga_on_a_tour():
    p = ypea.problems.random_tsp(30, seed=1)
    ls = ypea.HillClimbing(moves={ypea.Permutation: ("inversion",)}, restart=False)
    plain = ypea.GA(max_nfe=20_000, space="encoded").solve(p, seed=0)
    r = ypea.GA(local_search=ls, local_search_nfe=200, max_nfe=20_000, space="encoded").solve(p, seed=0)
    assert r.best.obj_value < 0.9 * plain.best.obj_value


def test_improved_rows_replace_the_children(sphere10):
    # every first solution gets a long local search: the first population is already good
    alg = ypea.GA(pop_size=5, max_iter=1, local_search=ypea.HillClimbing(restart=False), local_search_prob=1.0,
                  local_search_nfe=2000)
    r = alg.solve(sphere10, seed=0)
    assert np.all(alg.pop.F[:, 0] < 1e-6) and r.best.obj_value < 1e-6


def test_global_limits_inside_a_local_search(sphere10):
    ls = ypea.HillClimbing()
    r = ypea.GA(local_search=ls, local_search_prob=1.0, local_search_nfe=500, max_nfe=777).solve(sphere10, seed=0)
    assert r.nfe == 777 and r.stop_reason == "max_nfe"
    r = ypea.GA(local_search=ls, local_search_prob=1.0, local_search_nfe=5000, target=1e-3,
                max_nfe=100_000).solve(sphere10, seed=0)
    assert r.stop_reason == "target" and r.nfe < 100_000


@pytest.mark.parametrize("seed", [0, ypea.StudioRng(7)], ids=["numpy", "studio"])
def test_ask_tell_and_pickle(seed, sphere10):
    alg = ypea.DE(local_search=ypea.HillClimbing(), local_search_prob=0.2, local_search_nfe=30, max_nfe=600)
    run = alg.ask_tell(sphere10, seed=seed)
    drive(run, sphere_obj)
    same(run.result(), alg.solve(sphere10, seed=seed))
    again = pickle.loads(pickle.dumps(alg)).solve(sphere10, seed=seed)
    assert np.array_equal(again.history.trace_obj_value, alg.solve(sphere10, seed=seed).history.trace_obj_value)


def test_settings_are_checked(sphere10):
    for cls, kw in [(ypea.HillClimbing, {"local_search": ypea.HillClimbing()}),
                    (ypea.GA, {"local_search": "hc"}), (ypea.GA, {"local_search_prob": 2}),
                    (ypea.GA, {"local_search_nfe": 0})]:
        with pytest.raises(ValueError):
            cls(**kw)
    with pytest.raises(ValueError):
        ypea.Sequence([ypea.GA()], local_search=ypea.HillClimbing())
    p = ypea.Problem(ypea.Real("x", 3), lambda s: s.x[:2], n_obj=2)
    with pytest.raises(ValueError, match="scalarize"):
        ypea.NSGAII(local_search=ypea.HillClimbing()).solve(p, seed=0)
