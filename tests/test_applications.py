"""The application examples build correct models."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ypea

APPS = Path(__file__).resolve().parent.parent / "examples" / "applications"
pytestmark = pytest.mark.skipif(not APPS.exists(), reason="the examples folder is not part of this copy")


@pytest.fixture(scope="module")
def job_shop():
    sys.path.insert(0, str(APPS))
    import job_shop

    yield job_shop
    sys.path.remove(str(APPS))


def test_job_shop_schedule_is_feasible(job_shop):
    machines, times = job_shop.read_instance(job_shop.FT10)
    order = np.random.default_rng(1).permutation(machines.size)
    starts = job_shop.schedule(order, machines, times)
    ends = starts + times
    assert np.all(starts[:, 1:] >= ends[:, :-1])  # each job keeps its operation order
    for m in range(machines.shape[1]):  # a machine runs one operation at a time
        on = np.argsort(starts[machines == m])
        assert np.all(starts[machines == m][on][1:] >= ends[machines == m][on][:-1])


def test_job_shop_ft06_reaches_the_optimum(job_shop):
    problem = job_shop.make_problem("ft06")
    result = ypea.SA(max_nfe=5_000, space="native").solve(problem, seed=0)
    assert result.best.obj_value == 55


def test_economic_dispatch_models_reproduce_the_published_best():
    sys.path.insert(0, str(APPS))
    import economic_dispatch as ed

    best_6 = np.array([447.5038, 173.3182, 263.4628, 139.0653, 165.4734, 87.1347])  # LB-MINLP (2018)
    cost, inside, balance = ed.dispatch_6(SimpleNamespace(power=best_6))
    assert cost == pytest.approx(15449.90, abs=0.01)
    assert max(inside) < 0 and abs(balance[0]) < 1e-3
    assert ed.losses(best_6) == pytest.approx(12.9582, abs=1e-4)

    best_13 = np.array([628.3185, 149.5997, 222.7491, 109.8665, 109.8665, 109.8665, 109.8665, 109.8665,
                        60, 40, 40, 55])  # HGA and DSD, unit 13 takes the rest (55 MW)
    cost, out_of_range = ed.dispatch_13(SimpleNamespace(power=best_13))
    assert cost == pytest.approx(17963.83, abs=0.01)
    assert out_of_range[0] <= 0


def test_pid_ziegler_nichols_reference():
    sys.path.insert(0, str(APPS))
    import pid_tuning as pid

    itae, limits = pid.tuning_objective(SimpleNamespace(gains=pid.ZIEGLER_NICHOLS[None]))
    assert itae[0] == pytest.approx(5.54, abs=0.01)
    assert limits[0, 0] + 0.05 == pytest.approx(0.54, abs=0.01)  # 54 percent overshoot
    unstable = np.array([[20.0, 20.0, 0.0]])
    assert pid.tuning_objective(SimpleNamespace(gains=unstable))[0][0] > 1e6


def test_port1_data():
    mean, cov, frontier = ypea.problems.port1()
    assert mean.shape == (31,) and cov.shape == (31, 31) and frontier.shape == (2000, 2)
    assert np.allclose(cov, cov.T) and np.linalg.eigvalsh(cov).min() > 0
    # the top of the frontier is the single asset with the highest mean return
    top = np.argmax(frontier[:, 0])
    assert frontier[top, 0] == pytest.approx(mean.max())
    assert frontier[top, 1] == pytest.approx(cov[np.argmax(mean), np.argmax(mean)], rel=1e-6)


def test_portfolio_weights_respect_the_minimum_share():
    sys.path.insert(0, str(APPS))
    import portfolio

    share = np.random.default_rng(1).random((5, portfolio.N_ASSETS))
    share[0] = 0.0
    w = portfolio.weights(share)
    assert np.allclose(w.sum(axis=1), 1) and w.min() >= portfolio.MIN_SHARE - 1e-12



def test_supply_chain_exact_front():
    sys.path.insert(0, str(APPS))
    import supply_chain as sc

    front = sc.exact_front()
    assert len(front) == 13
    assert front[0] == pytest.approx([5971.951, 365.239], abs=1e-3)
    cost, co2, excess = sc.cost_and_co2(np.zeros((1, sc.N_SITES), dtype=int))  # every site closed
    assert np.isinf(cost[0]) and np.isinf(excess[0])


def test_system_identification_exact_best_is_the_true_model():
    sys.path.insert(0, str(APPS))
    import system_identification as si

    terms, value = si.exact_best()  # all 2^15 structures
    assert si.term_names(terms, 2) == si.TRUE_TERMS
    assert value == pytest.approx(-3001.28, abs=0.01)
    assert si.forward_selection(2)[1] == pytest.approx(value + 7.58, abs=0.01)  # greedy misses it


def test_system_identification_ga_finds_the_true_model():
    sys.path.insert(0, str(APPS))
    import system_identification as si

    result = ypea.GA(max_nfe=3_000, space="native").solve(si.make_problem(3), seed=1)
    assert si.term_names(result.best.solution.terms == 1, 3) == si.TRUE_TERMS
    assert result.best.obj_value == pytest.approx(-2994.40, abs=0.01)
    names, regressors, target = si.candidate_terms(si.Y_ESTIMATION, si.U_ESTIMATION, 3)
    coefficients = si.fit(np.isin(names, si.TRUE_TERMS), regressors, target)
    assert np.allclose(coefficients, [0.7, 1.0, -1.0, 0.3, -0.2], atol=0.07)


# the SINTEF C101 solution (Hasle and Kloster) cut down to the first 25 and 50 customers
C101_ROUTES = {
    25: [[5, 3, 7, 8, 10, 11, 9, 6, 4, 2, 1], [13, 17, 18, 19, 15, 16, 14, 12], [20, 24, 25, 23, 22, 21]],
    50: [[5, 3, 7, 8, 10, 11, 9, 6, 4, 2, 1], [13, 17, 18, 19, 15, 16, 14, 12],
         [20, 24, 25, 27, 29, 30, 28, 26, 23, 22, 21], [32, 33, 31, 35, 37, 38, 39, 36, 34],
         [43, 42, 41, 40, 44, 46, 45, 48, 50, 49, 47]],
}


@pytest.mark.parametrize("n, double, truncated", [(25, 191.8136, 191.3), (50, 363.2468, 362.4)])
def test_vrptw_split_reproduces_the_optimal_routes(n, double, truncated):
    sys.path.insert(0, str(APPS))
    import vrptw

    data = vrptw.Instance(n)
    order = []
    for route in C101_ROUTES[n]:
        for customer in route:
            order.append(customer - 1)
    distance, routes = vrptw.split(order, data)
    assert routes == C101_ROUTES[n]  # feasible, and the split keeps the routes
    assert distance == pytest.approx(double, abs=1e-4)
    # the proven optimum of exact methods truncates every arc to one decimal (Kohl et al. 1999)
    floored = 0.0
    for route in routes:
        stops = [0] + route + [0]
        for a, b in zip(stops[:-1], stops[1:], strict=True):
            floored += np.floor(10 * data.distance[a][b] + 1e-9) / 10
    assert floored == pytest.approx(truncated, abs=1e-9)


def test_vrptw_mmas_reaches_the_best_known_25():
    sys.path.insert(0, str(APPS))
    import vrptw

    problem = vrptw.make_problem(25)
    result = ypea.MMAS(heuristic=vrptw.closeness, max_nfe=8_000).solve(problem, seed=0)
    distance, routes = vrptw.split(result.best.solution.order, problem.info["data"])
    assert round(distance, 2) == 191.81 and len(routes) == 3


# the printed 300-element symmetric designs of Goudos and Sahalos (2016, Figs. 2 and 4), center first,
# with the published peak side lobe level and the level on a fine grid
GOUDOS_300 = [
    ("111111111111111111111111111111111111111111111111111111111111111111101111111"
     "101011101011111011010001001100111101001110000000000100001010110010000111001", -24.67, -24.53),
    ("111111111111111111111111111111111111111111111111111111111111111111111011111"
     "111001111011111000100110111001001110000101010010001000000001000101001101011", -24.70, -24.64),
]


@pytest.mark.parametrize("design, published, fine", GOUDOS_300)
def test_antenna_array_reproduces_published_designs(design, published, fine):
    sys.path.insert(0, str(APPS))
    import antenna_array

    bits = []
    for c in design:
        bits.append(int(c))
    on = np.array([bits], dtype=float)
    # the paper samples the pattern every 0.1 degree
    theta = np.radians(np.linspace(0, 90, 901))
    coarse = antenna_array.pair_pattern(150, np.sin(theta))
    assert antenna_array.peak_side_lobe(on, coarse)[0] == pytest.approx(published, abs=0.005)
    # a fine grid finds slightly higher peaks between the samples
    dense = antenna_array.pair_pattern(150, np.linspace(0, 1, 20_001))
    assert antenna_array.peak_side_lobe(on, dense)[0] == pytest.approx(fine, abs=0.005)


def test_antenna_array_full_array_and_short_ils():
    sys.path.insert(0, str(APPS))
    import antenna_array

    full = antenna_array.peak_side_lobe(np.ones((1, antenna_array.HALF)))[0]
    assert full == pytest.approx(-13.26, abs=0.01)  # the first side lobe of a uniform array
    result = ypea.ILS(max_nfe=10_000).solve(antenna_array.make_problem(), seed=1)
    assert result.best.obj_value < -20


@pytest.fixture(scope="module")
def water_network():
    sys.path.insert(0, str(APPS))
    import water_network

    yield water_network
    sys.path.remove(str(APPS))


# published designs in inches: the two-loop optimum (419 000 $), the Hanoi best known design (6.081 M$,
# Sedki and Ouazar 2012) and the Savic and Walters (1997) design, feasible only with a smaller constant
TWO_LOOP_BEST = [18, 10, 16, 4, 16, 10, 10, 1]
HANOI_BEST = [40] * 9 + [30, 24, 24, 20, 16, 12, 12, 16, 24, 20, 40, 20, 12, 40, 30, 30, 20, 12, 12, 16, 12, 12,
                         16, 16, 24]
HANOI_SAVIC_WALTERS = [40] * 9 + [30, 24, 24, 20, 16, 12, 12, 16, 20, 20, 40, 20, 12, 40, 30, 30, 20, 12, 12, 16, 16,
                                  12, 12, 16, 20]


def test_water_network_two_loop_optimum(water_network):
    net = water_network.Network("two-loop")
    choice = np.searchsorted(net.diameters_inch, TWO_LOOP_BEST)[None, :]
    assert water_network.design_cost(choice, net)[0] == 419_000
    pressure = water_network.pressures(choice, net)[0]
    # published pressure heads (Zhou, Gao and Simpson 2013, Table VI)
    assert np.allclose(pressure, [53.24, 30.49, 43.44, 33.78, 30.43, 30.54], atol=0.05)


def test_water_network_hanoi_published_designs(water_network):
    net = water_network.Network("hanoi")
    best = np.searchsorted(net.diameters_inch, HANOI_BEST)[None, :]
    assert water_network.design_cost(best, net)[0] == pytest.approx(6_081_119, abs=1)
    pressure = water_network.pressures(best, net)[0]
    assert pressure.min() == pytest.approx(30.006, abs=1e-3)
    assert net.node_ids[np.argmin(pressure)] == 13
    other = np.searchsorted(net.diameters_inch, HANOI_SAVIC_WALTERS)[None, :]
    assert water_network.pressures(other, net)[0].min() < 29.8  # infeasible with the constant 10.667


def test_graph_coloring_matches_the_dimacs_graphs():
    sys.path.insert(0, str(APPS))
    import graph_coloring

    # edge counts of the DIMACS queen graphs, and DSATUR above the chromatic number
    for n, n_edges, greedy in [(6, 290, 9), (7, 476, 11), (8, 728, 12)]:
        edges = graph_coloring.queen_graph(n)
        assert len(edges) == n_edges
        color = graph_coloring.dsatur(n * n, edges)
        assert color.max() + 1 == greedy
        assert not np.any(color[edges[:, 0]] == color[edges[:, 1]])
    # queen7_7: the coloring (2 row + column) mod 7 has no conflicts, and a row is a clique of 7,
    # so the chromatic number is exactly 7
    color = []
    for v in range(49):
        row, col = divmod(v, 7)
        color.append((2 * row + col) % 7)
    edges = graph_coloring.queen_graph(7)
    assert graph_coloring.conflicts(SimpleNamespace(color=np.array(color)), edges) == 0


def test_graph_coloring_tabu_search_finds_the_chromatic_number():
    sys.path.insert(0, str(APPS))
    import graph_coloring

    result = graph_coloring.tabu_search(200_000).solve(graph_coloring.make_problem(6, 7), seed=1)
    assert result.best.obj_value == 0


def test_inventory_simulation_exact_cases():
    sys.path.insert(0, str(APPS))
    import inventory

    s = np.array([[10, 5, 5, 5, 5]])
    q = np.array([[20, 5, 6, 7, 8]])
    # no demand: no sales, no orders, every location holds S units every day
    none = np.zeros((3, inventory.WARM_UP + inventory.DAYS, 4))
    cost = inventory.simulate(s, q, demand=none, by_location=True)[0]
    assert np.allclose(cost, (s + q)[0] * 1.0)
    assert inventory.simulate(s, q, demand=none)[0] == cost.sum()

    # with a warehouse that never runs short, a shop's cost does not depend on the other shops
    big_s = np.array([[10_000, 9, 13, 17, 21], [10_000, 9, 30, 2, 50]])
    big_q = np.array([[10_000, 11, 14, 14, 17], [10_000, 11, 5, 60, 1]])
    cost = inventory.simulate(big_s, big_q, by_location=True)
    assert cost[0, 1] == cost[1, 1]


def test_inventory_cmaes_beats_tuning_each_location_alone():
    sys.path.insert(0, str(APPS))
    import inventory

    alone = inventory.simulate(inventory.TUNED_ALONE_S[None], inventory.TUNED_ALONE_Q[None])[0]
    assert round(alone, 2) == 141.45
    result = ypea.CMAES(pop_size=50, max_nfe=2_000).solve(inventory.make_problem(), seed=1)
    assert result.best.obj_value < 0.96 * alone


# the optimal tours of TSPLIB (eil51.opt.tour and st70.opt.tour), cities numbered from 1
TSP_OPTIMAL_TOURS = {
    "eil51": """1 22 8 26 31 28 3 36 35 20 2 29 21 16 50 34 30 9 49 10 39 33 45 15 44 42 40 19 41 13 25 14 24
                43 7 23 48 6 27 51 46 12 47 18 4 17 37 5 38 11 32""",
    "st70": """1 36 29 13 70 35 31 69 38 59 22 66 63 57 15 24 19 7 2 4 18 42 32 3 8 26 55 49 28 14 20 30 44 68
               27 46 25 45 39 61 40 9 17 43 41 6 53 5 10 52 60 12 34 21 33 62 54 48 67 11 64 65 56 51 50 58
               37 47 16 23""",
}


@pytest.mark.parametrize("name", ["eil51", "st70"])
def test_tsp_optimal_tour_gives_the_tsplib_optimum(name):
    sys.path.insert(0, str(APPS))
    import tsp

    problem = tsp.make_problem(name)
    tour = np.array(TSP_OPTIMAL_TOURS[name].split(), dtype=int) - 1
    assert sorted(tour) == list(range(len(tour)))
    assert problem.optimum == ypea.problems.TSPLIB_OPTIMA[name]
    assert problem.evaluate(problem.decode_one(problem.encode({"tour": tour}))) == (problem.optimum, 0.0)


def test_tsp_mmas_gets_close_on_eil51():
    sys.path.insert(0, str(APPS))
    import tsp

    problem = tsp.make_problem("eil51")
    result = ypea.MMAS(heuristic=tsp.closeness, max_nfe=20_000).solve(problem, seed=1)
    assert result.best.obj_value <= 1.03 * problem.optimum


def test_project_scheduling_data_and_feasible_schedules():
    sys.path.insert(0, str(APPS))
    import project_scheduling

    project = project_scheduling.Project(project_scheduling.J6021_4, project_scheduling.CAPACITY)
    assert project.n == 62 and sum(project.duration) == 296  # the horizon of the PSPLIB file
    assert project_scheduling.latest_finish(project)[-1] == 64  # its critical path (MPM time)
    rng = np.random.default_rng(1)
    for _ in range(20):
        start = project_scheduling.schedule(rng.permutation(60).tolist(), project)
        use = np.zeros((start[-1] + 1, 4))
        for j in range(project.n):
            for k in project.successors[j]:
                assert start[k] >= start[j] + project.duration[j]
            use[start[j]:start[j] + project.duration[j]] += project.demand[j]
        assert np.all(use <= project.capacity)
        assert start[-1] >= 95  # never below the proven optimum


# an activity list that decodes to the optimal makespan of 95 (found by GA with hill climbing)
J6021_4_OPTIMAL_ORDER = [
    5, 4, 1, 15, 10, 0, 12, 27, 3, 39, 6, 2, 34, 11, 13, 7, 9, 14, 16, 22, 26, 52, 36, 28, 24, 19, 35, 25, 20, 17,
    18, 47, 44, 32, 29, 30, 8, 37, 38, 23, 41, 43, 40, 56, 21, 45, 50, 53, 42, 54, 49, 46, 33, 31, 55, 48, 58, 51,
    59, 57,
]


def test_project_scheduling_reaches_the_proven_optimum():
    sys.path.insert(0, str(APPS))
    import project_scheduling

    project = project_scheduling.Project(project_scheduling.J6021_4, project_scheduling.CAPACITY)
    start = project_scheduling.schedule(J6021_4_OPTIMAL_ORDER, project)
    use = np.zeros((start[-1] + 1, 4))
    for j in range(project.n):
        for k in project.successors[j]:
            assert start[k] >= start[j] + project.duration[j]
        use[start[j]:start[j] + project.duration[j]] += project.demand[j]
    assert np.all(use <= project.capacity)
    assert start[-1] == 95  # the optimum listed by PSPLIB


def test_project_scheduling_sampled_start_beats_the_priority_rules():
    sys.path.insert(0, str(APPS))
    import project_scheduling

    problem = project_scheduling.make_problem()
    start = project_scheduling.sampled_orders(problem.info["project"], 100, seed=0)
    result = ypea.GA(space="native", x0=start, max_nfe=3_000).solve(problem, seed=0)
    assert result.best.obj_value <= 99  # the best priority rule gives 109
