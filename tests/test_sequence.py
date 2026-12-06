"""Sequence: several algorithms one after another on one budget, one best and one Result."""

import pickle

import numpy as np
import pytest
from problems import sphere_obj
from test_ask_tell import drive, same

import ypea


def stages_of(r):
    return [(s["algorithm"], s["start_nfe"], s["end_nfe"], s["stop_reason"]) for s in r.extra["stages"]]


def test_shares_split_one_exact_budget(sphere10):
    r = ypea.Sequence([ypea.GA(), ypea.HillClimbing()], shares=[0.8, 0.2], max_nfe=5000).solve(sphere10, seed=0)
    assert r.nfe == 5000 and r.stop_reason == "max_nfe"
    assert stages_of(r) == [("GA", 0, 4000, "max_nfe"), ("HC", 4000, 5000, "max_nfe")]
    assert r.history.trace_nfe[-1] <= 5000 and r.iterations == r.extra["stages"][-1]["end_iteration"]


def test_stage_limits_and_the_last_stage_takes_the_rest(sphere10):
    r = ypea.Sequence([ypea.PSO(max_iter=10), ypea.DE(max_nfe=1000), ypea.HillClimbing()],
                      max_nfe=6000).solve(sphere10, seed=0)
    (a, _, e1, s1), (b, s2, e2, r2), (c, s3, e3, _) = stages_of(r)
    assert s1 == "max_iter" and s2 == e1 and e2 - s2 == 1000 and r2 == "max_nfe" and e3 == 6000 == r.nfe


def test_a_stop_request_ends_the_stage_and_the_last_one_ends_the_run(sphere10):
    r = ypea.Sequence([ypea.SA(max_iter=5), ypea.HillClimbing(restart=False)]).solve(sphere10, seed=0)
    assert r.stop_reason == "local_optimum" and stages_of(r)[0][3] == "max_iter"


def test_the_next_stage_starts_from_the_best_solutions(sphere10):
    r = ypea.Sequence([ypea.DE(pop_size=20, max_iter=5), ypea.HillClimbing()], max_nfe=400).solve(
        sphere10, seed=0, keep_evaluations=True)
    start = r.extra["stages"][1]["start_nfe"]
    best_before = np.argmin(r.evaluations.obj_values[:start])
    assert np.array_equal(r.evaluations.positions[start], r.evaluations.positions[best_before])


def test_population_handoff_size(sphere10):
    seq = ypea.Sequence([ypea.PSO(pop_size=30, max_iter=3), ypea.GA(pop_size=10, max_iter=2)])
    r = seq.solve(sphere10, seed=0, keep_evaluations=True)
    start = r.extra["stages"][1]["start_nfe"]
    first = r.evaluations.obj_values[start:start + 10]
    assert np.allclose(np.sort(first), np.sort(r.evaluations.obj_values[:start])[:10])


def test_target_and_max_iter_end_the_whole_run(sphere10):
    r = ypea.Sequence([ypea.GA(max_iter=5), ypea.CMAES()], target=1e-3, max_nfe=50_000).solve(sphere10, seed=0)
    assert r.stop_reason == "target" and r.nfe < 50_000
    r = ypea.Sequence([ypea.GA(), ypea.CMAES()], max_iter=7).solve(sphere10, seed=0)
    assert r.iterations == 7 and r.stop_reason == "max_iter"


def test_x0_goes_to_the_first_stage(sphere10):
    x0 = np.full(10, 0.5)  # the optimum of sphere10 in codes
    r = ypea.Sequence([ypea.HillClimbing(), ypea.PSO()], x0=x0, max_nfe=50).solve(sphere10, seed=0)
    assert r.best.obj_value == 0


def test_reproducible_picklable_and_stages_untouched(sphere10):
    stages = [ypea.GA(max_iter=3), ypea.TabuSearch()]
    seq = ypea.Sequence(stages, max_nfe=1500)
    a = seq.solve(sphere10, seed=4)
    b = pickle.loads(pickle.dumps(seq)).solve(sphere10, seed=4)
    assert np.array_equal(a.history.trace_obj_value, b.history.trace_obj_value) and a.nfe == b.nfe
    assert not hasattr(stages[0], "evaluator")
    assert seq.solve(sphere10, seed=ypea.StudioRng(5)).nfe == 1500


@pytest.mark.parametrize("seed", [0, ypea.StudioRng(7)], ids=["numpy", "studio"])
def test_ask_tell_gives_the_same_result(seed, sphere10):
    alg = ypea.Sequence([ypea.DE(max_iter=3), ypea.HillClimbing()], max_nfe=300)
    run = alg.ask_tell(sphere10, seed=seed)
    drive(run, sphere_obj)
    same(run.result(), alg.solve(sphere10, seed=seed))


def test_nested_and_multi_objective():
    p = ypea.Problem(ypea.Real("x", 5), lambda s: np.array([s.x[0], 1 - np.sqrt(s.x[0]) + s.x[1:].sum()]), n_obj=2)
    r = ypea.Sequence([ypea.NSGAII(max_iter=5), ypea.Sequence([ypea.SPEA2(max_iter=3), ypea.MOEAD()])],
                      max_nfe=3000).solve(p, seed=0)
    assert r.nfe == 3000 and len(r.front) > 5 and len(r.extra["stages"]) == 2


def test_settings_are_checked(sphere10):
    for kw in [{"stages": []}, {"stages": [ypea.GA()], "shares": [0.5], "max_nfe": 100},
               {"stages": [ypea.GA(), ypea.DE()], "shares": [0.5, 0.5]}, {"stages": [ypea.GA, ypea.DE()]},
               {"stages": [ypea.GA(), ypea.NSGAII()]}]:
        with pytest.raises((ValueError, TypeError)):
            ypea.Sequence(**kw)
    with pytest.raises(ValueError):
        ypea.Sequence([ypea.GA(), ypea.AntSystem()]).solve(sphere10, seed=0)  # ants need discrete variables


class _Probe(ypea.RandomSearch):
    """Random search that records progress() at each iteration."""

    def __init__(self, *, trace=None, **kwargs):
        self.trace = trace if trace is not None else []
        super().__init__(**kwargs)

    def iterate(self):
        self.trace.append(self.progress())
        super().iterate()


def test_progress_of_a_later_stage_counts_from_its_start(sphere10):
    # stage 2 gets 500 of 1000 evaluations: its progress must run from about 0 to about 1,
    # not start at (500 + 10) / 500 (the bug of 1.0.0)
    trace = []
    alg = ypea.Sequence([ypea.RandomSearch(pop_size=10), _Probe(pop_size=10, trace=trace)],
                        shares=[0.5, 0.5], max_nfe=1000)
    alg.solve(sphere10, seed=1)
    assert len(trace) == 49  # 10 evaluations at the start of the stage, then 10 per iteration
    assert trace[0] == pytest.approx(10 / 500)
    assert trace[-1] == pytest.approx(490 / 500)


class _SizeProbe(ypea.LSHADE):
    """L-SHADE that records its planned population size at each iteration."""

    def __init__(self, *, trace=None, **kwargs):
        self.trace = trace if trace is not None else []
        super().__init__(**kwargs)

    def iterate(self):
        self.trace.append(self.planned_size())
        super().iterate()


def test_lshade_shrinks_its_population_over_a_later_stage(sphere10):
    # the linear reduction must start near the initial size in stage 2, not at the minimum
    trace = []
    alg = ypea.Sequence([ypea.DE(), _SizeProbe(trace=trace)], shares=[0.5, 0.5], max_nfe=20_000)
    alg.solve(sphere10, seed=1)
    assert trace[0] > 150  # 18 d = 180 at the start, minus one generation of reduction
    assert trace[-1] <= 10
