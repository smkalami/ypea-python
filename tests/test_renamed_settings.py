"""Old setting names still work until ypea 2.0, with a DeprecationWarning."""
import warnings

import numpy as np
import pytest

import ypea

SPHERE = ypea.Problem(ypea.Real("x", shape=4, lb=-5, ub=5), lambda s: float(np.sum(s.x**2)))
TSP = ypea.problems.circle_tsp(8, seed=1)
TWO = ypea.Problem(ypea.Real("x", shape=5, lb=0, ub=1), lambda s: ypea.benchmarks.zdt1(s.x), vectorized=True, n_obj=2)

# class, old settings, the same settings under the new names, problem (values differ from the defaults)
RENAMED = [
    (ypea.PSO, {"wdamp": 0.9, "w_final": None}, {"w_damp": 0.9, "w_final": None}, SPHERE),
    (ypea.BA, {"type": "prob"}, {"variant": "probabilistic"}, SPHERE),
    (ypea.CA, {"selection": False}, {"survival": "offspring"}, SPHERE),
    (ypea.CA, {"selection": True}, {"survival": "best"}, SPHERE),
    (ypea.MOEAD, {"batch": True}, {"update": "generational"}, TWO),
    (ypea.MOEAD, {"batch": False}, {"update": "steady"}, TWO),
    (ypea.BBO, {"mutation_prob": 0.3}, {"mutation_rate": 0.3}, SPHERE),
    (ypea.MOPSO, {"mutation_rate": 0.25}, {"mutation_decay": 0.25}, TWO),
    (ypea.HillClimbing, {"strategy": "best"}, {"improvement": "best"}, SPHERE),
    (ypea.VNS, {"strategy": "best"}, {"improvement": "best"}, SPHERE),
    (ypea.ILS, {"strategy": "best"}, {"improvement": "best"}, SPHERE),
    (ypea.GRASP, {"strategy": "best"}, {"improvement": "best"}, TSP),
    (ypea.IPOPCMAES, {"incpopsize": 3}, {"pop_size_factor": 3}, SPHERE),
]


def fingerprint(r):
    if r.front is not None:
        return r.front.obj_values.tolist()
    return r.history.trace_obj_value.tolist(), r.best.position.tolist()


@pytest.mark.parametrize(("cls", "old", "new", "problem"), RENAMED, ids=lambda x: getattr(x, "__name__", None))
def test_old_name_warns_and_gives_the_same_run(cls, old, new, problem):
    with pytest.warns(DeprecationWarning, match=next(iter(old))) as record:
        a = cls(max_nfe=300, **old)
    assert record[0].filename == __file__  # the warning points at the caller
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = cls(max_nfe=300, **new)
        assert a.params() == b.params()
        assert not (set(old) - set(new)) & set(b.params())  # only the new names are listed
        assert cls(**b.params()).params() == b.params()
    assert fingerprint(a.solve(problem, seed=4)) == fingerprint(b.solve(problem, seed=4))


@pytest.mark.parametrize(("cls", "old", "new", "problem"), RENAMED, ids=lambda x: getattr(x, "__name__", None))
def test_old_and_new_name_together_raise(cls, old, new, problem):
    with pytest.raises(TypeError, match="not both"):
        cls(**old, **{k: v for k, v in new.items() if k not in old})


def test_new_values_are_checked():
    for cls, kw in [(ypea.CA, {"survival": True}), (ypea.MOEAD, {"update": "batch"}), (ypea.BA, {"variant": "x"})]:
        with pytest.raises(ValueError, match=next(iter(kw))):
            cls(**kw)


def test_ga_roulette_aliases_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ypea.GA().selection == "roulette"
        for name in ("roulettewheel", "rw", "Roulette"):
            assert ypea.GA(selection=name).selection == "roulette"


@pytest.mark.filterwarnings("ignore:tuning stopped")
def test_tune_takes_an_old_name_in_fixed():
    pytest.importorskip("scipy")
    with pytest.warns(DeprecationWarning, match="strategy") as record:
        r = ypea.tune(ypea.HillClimbing, [SPHERE], budget=100, max_nfe_per_run=50, fixed={"strategy": "best"})
    assert record[0].filename == __file__
    assert r.fixed == {"improvement": "best"} and "improvement" not in r.best
