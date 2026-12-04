"""Specific checks of HillClimbing, TabuSearch and VNS."""

import numpy as np
import pytest

import ypea


def line(value=2):
    # minimize x on 0..4: from x = 2 the step moves give 1 (better) and 3 (worse)
    p = ypea.Problem(ypea.Integer("i", 1, lb=0, ub=4), lambda s: float(s.i[0]))
    return p, p.encode({"i": np.array([value])})


class Forbid(ypea.TabuSearch):
    """Makes the move to x = 1 tabu before the first iteration."""

    def initialize(self):
        super().initialize()
        self.memory[1] = 10**9  # attribute (component 0, value 1) of the only variable


@pytest.mark.parametrize("aspiration, expected", [(True, 1), (False, 3)])
def test_aspiration_allows_a_tabu_move_to_a_new_best(aspiration, expected):
    p, x0 = line()
    ts = Forbid(max_iter=1, x0=x0, aspiration=aspiration, moves={"i": ("step",)})
    ts.solve(p, seed=0)
    assert p.decode_one(ts.pop.X[0]).i[0] == expected


def test_tabu_search_accepts_worse_moves_and_avoids_cycles():
    p, x0 = line(0)
    r = ypea.TabuSearch(max_iter=6, x0=x0, tenure=2, moves={"i": ("step",)}).solve(p, seed=0, keep_evaluations=True)
    # at the optimum 0 it must move up to 1, and the tabu on value 0 then pushes it to 2
    assert r.best.obj_value == 0 and np.max(r.evaluations.obj_values) >= 2


def test_hill_climbing_stops_at_a_local_optimum_without_restart():
    p, x0 = line()
    r = ypea.HillClimbing(x0=x0, restart=False, max_nfe=1000).solve(p, seed=0)
    # x0, then at most three passes of 6 moves
    assert r.stop_reason == "local_optimum" and r.best.obj_value == 0 and r.nfe <= 18


def test_hill_climbing_restarts_and_best_improvement():
    p = ypea.problems.circle_tsp(12, seed=1)
    for improvement in ("first", "best"):
        r = ypea.HillClimbing(improvement=improvement, max_nfe=5000).solve(p, seed=0)
        assert r.extra["restarts"] > 0 and r.best.obj_value == pytest.approx(p.optimum)


def test_tenure_options_and_cap():
    p = ypea.Problem(ypea.Binary("b", 3), lambda s: float(np.sum(s.b)))
    for tenure in (7, (2, 5), "sqrt"):
        r = ypea.TabuSearch(tenure=tenure, max_nfe=200).solve(p, seed=0)
        assert r.best.obj_value == 0  # a tenure of 7 on 3 bits is capped, so the search still moves


@pytest.mark.parametrize("variant", ["basic", "general", "reduced"])
@pytest.mark.parametrize("k_max", [1, 3, "size"])
def test_vns_variants(variant, k_max):
    p = ypea.problems.circle_tsp(12, seed=1)
    r = ypea.VNS(variant=variant, k_max=k_max, shaking="random" if k_max == 3 else "distinct",
                 max_nfe=3000).solve(p, seed=0)
    assert r.nfe == 3000 and r.best.obj_value < 1.3 * p.optimum


def test_settings_are_checked():
    for cls, kw in [(ypea.HillClimbing, {"improvement": "all"}), (ypea.HillClimbing, {"pop_size": 5}),
                    (ypea.TabuSearch, {"tenure": (5, 2)}), (ypea.TabuSearch, {"tabu_rule": "any"}),
                    (ypea.VNS, {"k_max": 0}), (ypea.VNS, {"variant": "skewed"})]:
        with pytest.raises(ValueError):
            cls(**kw)
    p = ypea.problems.circle_tsp(8, seed=1)
    with pytest.raises(ValueError, match="unknown move kinds"):
        ypea.HillClimbing(moves={ypea.Permutation: ("2-opt",)}).solve(p, seed=0)


def test_multi_objective_is_refused():
    p = ypea.Problem(ypea.Real("x", 2), lambda s: s.x, n_obj=2)
    with pytest.raises(ValueError, match="scalarize"):
        ypea.VNS().solve(p, seed=0)
