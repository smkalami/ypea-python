import json
import math

import numpy as np
import pytest
from problems import neg_sphere_obj, sphere_obj

import ypea
from ypea.experiment import Experiment, Report, stats, tables


def make_problems():
    return [
        ypea.Problem(ypea.Real("x", shape=3, lb=-5, ub=5), sphere_obj, name="sphere3", optimum=0.0),
        ypea.Problem(ypea.Real("x", shape=2, lb=-5, ub=5), neg_sphere_obj, "max", name="negsphere2"),
    ]


def make_exp(out, **kw):
    algs = {"PSO": ypea.PSO(pop_size=10), "DE": ypea.DE(pop_size=10)}
    return Experiment(algs, make_problems(), **{"runs": 3, "max_nfe": 200, "seed": 7, "output": out, **kw})


def strip_times(rec):
    rec = json.loads(json.dumps(rec))
    del rec["result"]["run_time"], rec["result"]["history"]["time"]
    return rec


def run_files(out):
    return {p.relative_to(out).as_posix(): strip_times(json.loads(p.read_text("utf-8")))
            for p in sorted((out / "runs").rglob("run_*.json"))}


def test_runs_resume_and_metadata(tmp_path):
    exp = make_exp(tmp_path).run()
    files = sorted((tmp_path / "runs").rglob("run_*.json"))
    assert len(files) == 2 * 2 * 3
    rec = json.loads((tmp_path / "runs/PSO/sphere3/run_0.json").read_text("utf-8"))
    assert rec["result"]["nfe"] == 200 and rec["sense"] == "min"
    assert rec["checkpoints"]["nfe"][0] == 2 and rec["checkpoints"]["nfe"][-1] == 200
    assert rec["checkpoints"]["error"][-1] == rec["result"]["error"]
    assert rec["checkpoints"]["error"] == sorted(rec["checkpoints"]["error"], reverse=True)
    meta = json.loads((tmp_path / "metadata.json").read_text("utf-8"))
    assert meta["versions"]["ypea"] == ypea.__version__ and meta["runs"] == 3
    # the caller's algorithms keep their own limits
    assert exp.algorithms["PSO"].max_nfe is None

    stamps = {f: f.stat().st_mtime_ns for f in files}
    make_exp(tmp_path).run()
    assert {f: f.stat().st_mtime_ns for f in files} == stamps  # nothing was run again

    # a changed setting changes the key, so only those runs are made again
    changed = make_exp(tmp_path, max_nfe=300)
    old_keys = {t["key"] for t in make_exp(tmp_path)._tasks()}
    assert not old_keys & {t["key"] for t in changed._tasks()}
    other = Experiment({"PSO": ypea.PSO(pop_size=12), "DE": ypea.DE(pop_size=10)}, make_problems(),
                       runs=3, max_nfe=200, seed=7, output=tmp_path)
    other.run()
    assert {f for f in files if f.stat().st_mtime_ns != stamps[f]} == set((tmp_path / "runs/PSO").rglob("*.json"))
    # an old record no longer counts once the settings changed
    assert len(Report.load(tmp_path).records("PSO", "sphere3")) == 3


def test_n_jobs_gives_identical_files(tmp_path):
    make_exp(tmp_path / "a", n_jobs=1).run()
    make_exp(tmp_path / "b", n_jobs=2).run()
    assert run_files(tmp_path / "a") == run_files(tmp_path / "b")


def first_value(out, label, problem):
    rec = json.loads((out / f"runs/{label}/{problem}/run_0.json").read_text("utf-8"))
    return rec["result"]["trace"]["obj_value"][0]


def test_seeds_do_not_depend_on_other_pairs(tmp_path):
    make_exp(tmp_path / "a").run()
    # numpy rule: independent streams (PSO and DE draw their first population the same way)
    assert first_value(tmp_path / "a", "PSO", "sphere3") != first_value(tmp_path / "a", "DE", "sphere3")
    p = make_problems()[1]
    Experiment({"DE": ypea.DE(pop_size=10)}, [p], runs=3, max_nfe=200, seed=7, output=tmp_path / "b").run()
    a, b = run_files(tmp_path / "a"), run_files(tmp_path / "b")
    assert all(b[k] == a[k] for k in b) and len(b) == 3


def test_studio_seed_rule(tmp_path):
    exp = make_exp(tmp_path, seeds="studio").run()
    rec = json.loads((tmp_path / "runs/DE/sphere3/run_2.json").read_text("utf-8"))
    assert rec["result"]["seed"] == {"studio": ypea.derive_seed(7, 2)}
    alone = ypea.DE(pop_size=10, max_nfe=200).solve(make_problems()[0], seed=ypea.StudioRng(ypea.derive_seed(7, 2)))
    assert rec["result"]["best"]["obj_value"] == alone.best.obj_value
    # common random numbers: the same first population for both algorithms
    assert first_value(tmp_path, "PSO", "sphere3") == first_value(tmp_path, "DE", "sphere3")
    assert exp.report().values("DE", "sphere3").shape == (3,)
    with pytest.raises(ValueError):
        make_exp(tmp_path, seeds="studio", seed=-1)


def test_in_memory_and_list_labels():
    exp = Experiment([ypea.DE(pop_size=10), ypea.DE(pop_size=12)], make_problems()[:1], runs=2, max_nfe=100)
    assert list(exp.algorithms) == ["DE", "DE (2)"]
    rep = exp.run().report()
    assert rep.values("DE (2)", "sphere3").shape == (2,)
    with pytest.raises(ValueError):
        Experiment([ypea.DE()], [make_problems()[0]] * 2)


def test_sweep():
    grid = {"pop_size": [10], "crossover_prob": [0.5, 0.8]}
    exp = Experiment.sweep(ypea.DE, grid, make_problems()[:1], runs=1, max_nfe=50)
    assert list(exp.algorithms) == ["DE(crossover_prob=0.5)", "DE(crossover_prob=0.8)"]
    alg = exp._algs["DE(crossover_prob=0.8)"]
    assert alg.crossover_prob == 0.8 and alg.pop_size == 10 and alg.max_nfe == 50
    exp = Experiment.sweep(ypea.DE, [{"beta_min": 0.3}, {"beta_min": 0.4, "crossover_prob": 0.1}], make_problems()[:1])
    assert list(exp.algorithms) == ["DE(beta_min=0.3)", "DE(beta_min=0.4, crossover_prob=0.1)"]


def test_exports_contain_the_numbers(tmp_path):
    pytest.importorskip("scipy", reason="the rank sum test needs pip install ypea[stats]")
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    make_exp(tmp_path).run()
    rep = Report.load(tmp_path)
    t = rep.table(baseline="DE")
    err = rep.values("PSO", "sphere3")
    assert np.allclose(err, [json.loads((tmp_path / f"runs/PSO/sphere3/run_{i}.json").read_text("utf-8"))
                             ["result"]["error"] for i in range(3)])
    mean = format(np.mean(err), ".3e")
    obj = format(np.median(rep.values("DE", "negsphere2")), ".3e")  # no optimum: objective values
    for text in (t.to_csv(tmp_path / "t.csv"), t.to_markdown(tmp_path / "t.md"), t.to_latex(tmp_path / "t.tex"),
                 t.to_html()):
        assert mean in text and obj in text
    tex = (tmp_path / "t.tex").read_text("utf-8")
    assert "−" not in tex and "\\toprule" in tex and "\\textbf{" in tex and "\\bottomrule" in tex
    assert "**" in t.to_markdown() and "vs DE" in t.to_csv()
    page = rep.save_html().read_text("utf-8")
    assert mean in page and "data:image/png;base64," in page and "PSO" in page


def test_partial_folder_and_dataframe(tmp_path):
    pytest.importorskip("scipy", reason="the rank sum test needs pip install ypea[stats]")
    make_exp(tmp_path).run()
    for f in (tmp_path / "runs/PSO/negsphere2").glob("*.json"):
        f.unlink()  # as if the experiment was interrupted
    rep = Report.load(tmp_path)
    t = rep.table(baseline="DE")
    assert ("negsphere2", "PSO") not in t.data["marks"] and ("sphere3", "PSO") in t.data["marks"]
    assert "n/a" in t.to_markdown()
    pytest.importorskip("pandas")
    df = t.to_dataframe()
    assert list(df.columns) == ["Problem", "Statistic", "PSO", "DE"] and len(df) == len(t.rows)


def test_table_marks_bold_and_ranks():
    pytest.importorskip("scipy", reason="the rank sum test needs pip install ypea[stats]")
    rng = np.random.default_rng(0)
    samples = {"f1": {"A": rng.random(10), "B": rng.random(10) + 5, "C": rng.random(10)},
               "f2": {"A": rng.random(10), "B": rng.random(10) + 5, "C": np.full(10, 9.0)},
               "f3": {"A": rng.random(10) - 5, "B": rng.random(10), "C": rng.random(10) + 5}}
    smaller = {"f1": True, "f2": True, "f3": False}  # f3 is a maximization
    t = tables.comparison_table(samples, ["A", "B", "C"], list(samples), smaller, baseline="A")
    assert t.data["marks"] == {("f1", "B"): "-", ("f1", "C"): "=", ("f2", "B"): "-", ("f2", "C"): "-",
                               ("f3", "B"): "+", ("f3", "C"): "+"}
    assert t.rows[-3][3]["text"] == "1/0/2" and t.rows[-3][4]["text"] == "1/1/1"
    assert "−" in t.to_markdown() and "$-$" in t.to_latex()
    mean_f3 = t.rows[10]
    assert mean_f3[1]["text"] == "Mean" and mean_f3[4]["bold"] and not mean_f3[2]["bold"]
    expected = stats.friedman([[np.mean(samples[p][a]) * (1 if smaller[p] else -1) for a in "ABC"]
                               for p in samples])["ranks"]
    assert np.allclose(t.data["friedman"]["ranks"], expected)


def test_tables_without_scipy(monkeypatch):
    monkeypatch.setattr(stats, "scipy_stats", lambda: None)
    samples = {"f": {"A": np.array([1.0, 2.0]), "B": np.array([3.0, 4.0])}}
    t = tables.comparison_table(samples, ["A", "B"], ["f"], {"f": True})
    assert "1.500e+00" in t.to_markdown() and "pip install ypea[stats]" in t.to_markdown()
    assert not t.data["marks"]
    with pytest.raises(ImportError, match="ypea\\[stats\\]"):
        stats.rank_sum([1, 2], [3, 4])


def test_rank_sum_matches_scipy():
    st = pytest.importorskip("scipy.stats", reason="the rank sum test needs pip install ypea[stats]")
    a = [0.11, 0.25, 0.31, 0.42, 0.18, 0.27, 0.33]
    b = [0.52, 0.47, 0.61, 0.38, 0.55, 0.49, 0.58]
    mark, p = stats.rank_sum(a, b)
    assert mark == "+" and p == st.mannwhitneyu(a, b, alternative="two-sided").pvalue
    assert stats.rank_sum(b, a)[0] == "-" and stats.rank_sum(a, b, smaller_is_better=False)[0] == "-"
    assert stats.rank_sum([1, 1, 1], [1, 1, 1]) == ("=", 1.0)


def test_friedman_by_hand_and_against_scipy():
    # 4 problems, 3 algorithms. Ranks per problem: (1,2,3), (1,3,2), (2,1,3), (1,2.5,2.5)
    v = [[1, 2, 3], [1, 3, 2], [5, 4, 6], [0, 7, 7]]
    fr = stats.friedman(v)
    assert np.allclose(fr["ranks"], [5 / 4, 8.5 / 4, 10.5 / 4])
    # 12n/(k(k+1)) (sum R^2 - k(k+1)^2/4) = 4 (12.96875 - 12) = 3.875, tie correction 1 - 6/96
    assert fr["chi2"] == pytest.approx(3.875 / (1 - 6 / 96))
    st = pytest.importorskip("scipy.stats", reason="p values need pip install ypea[stats]")
    ref = st.friedmanchisquare(*np.array(v, dtype=float).T)
    assert fr["chi2"] == pytest.approx(ref.statistic) and fr["p"] == pytest.approx(ref.pvalue)
    assert fr["f"] == pytest.approx(3 * fr["chi2"] / (4 * 2 - fr["chi2"]))
    # larger is better reverses the ranks
    assert np.allclose(stats.friedman(v, smaller_is_better=False)["ranks"], 4 - fr["ranks"])


def test_posthoc_matches_derrac_example():
    # Derrac et al. (2011), Example 6, Tables 12 and 13: k = 4, n = 25, SaDE is the control
    ranks = [2.48, 3.12, 2.44, 1.96]  # IPOP-CMA-ES, CHC, SS-BLX, SaDE
    ph = stats.posthoc(ranks, 25, control=3)
    assert [round(ph["z"][i], 6) for i in (1, 0, 2)] == [3.176791, 1.424079, 1.314534]
    assert [round(ph["p"][i], 6) for i in (1, 0, 2)] == [0.001489, 0.154424, 0.188667]
    # Holm: 3 p1, then max(previous, 2 p2), then max(previous, p3)
    assert ph["holm"][1] == pytest.approx(3 * ph["p"][1])
    assert ph["holm"][0] == pytest.approx(max(3 * ph["p"][1], 2 * ph["p"][0]))
    assert ph["holm"][2] == pytest.approx(max(ph["holm"][0], ph["p"][2]))
    assert math.isclose(stats.rankdata([3, 1, 3, 2]).sum(), 10)


def test_zero_below_follows_the_cec_rule(tmp_path):
    import ypea
    from ypea.experiment import Experiment

    p = ypea.benchmarks.problem("sphere", 3)
    exp = Experiment({"NM": ypea.NelderMead()}, [p], runs=2, max_nfe=3000, output=tmp_path / "e")
    exp.run()
    rep = exp.report()
    raw = rep.values("NM", p.name)
    rep.zero_below = 1e-8
    floored = rep.values("NM", p.name)
    assert np.all(raw < 1e-8) and np.all(floored == 0)


# several objectives


def mo_problems():
    return [ypea.benchmarks.multi_problem("zdt1", dim=6, front_points=200),
            ypea.benchmarks.multi_problem("dtlz2", m=3, front_points=100)]


def test_igd_and_hypervolume_are_stored_and_compared(tmp_path):
    algs = {"NSGA-II": ypea.NSGAII(pop_size=20), "RS": ypea.RandomSearch(pop_size=20)}
    exp = Experiment(algs, mo_problems(), runs=3, max_nfe=600, seed=1, output=tmp_path, checkpoints=(0.5, 1.0))
    rep = exp.run().report()
    meta = rep.metadata["problems"][0]["indicators"]
    assert meta["front_points"] == 200 and meta["ideal"] == [0.0, 0.0] and meta["ref_point"] == [1.1, 1.1]
    p = mo_problems()[1]
    rec = rep.records("RS", p.name)[0]
    front = np.array(rec["result"]["front"]["obj_values"])
    igd = ypea.indicators.igd(front, p.info["pareto_front"])
    assert rec["indicators"]["igd"] == pytest.approx(igd)
    # the DTLZ2 front spans [0, 1] in every objective, so the normalized values are the raw ones
    assert rec["indicators"]["hypervolume"] == pytest.approx(ypea.indicators.hypervolume(front, [1.1] * 3))
    cp = rec["checkpoints"]
    assert cp["nfe"] == [300, 600] and cp["igd"][1] == pytest.approx(igd) and cp["igd"][0] >= cp["igd"][1]
    assert cp["hypervolume"][0] <= cp["hypervolume"][1]
    # error means IGD with a true front, smaller is better, and hypervolume is larger is better
    t = rep.table(stats=("mean",))
    # without SciPy the last note says the rank sum test is missing
    assert (any("mean IGD" in n for n in t.notes) or stats.scipy_stats() is None) and rep.smaller_is_better(p.name)
    assert t.data["describe"][p.name]["RS"]["mean"] == pytest.approx(rep.values("RS", p.name, "igd").mean())
    assert not rep.smaller_is_better(p.name, "hypervolume")
    t = rep.table(metric="hypervolume", stats=("mean",))
    assert any("mean hypervolume" in n for n in t.notes) or stats.scipy_stats() is None
    assert t.data["friedman"]["ranks"].tolist() == [1.0, 2.0]  # NSGA-II beats random search
    grid, curves = rep.curves("RS", p.name, "igd")
    assert grid.tolist() == [300, 600] and curves[0].tolist() == pytest.approx(cp["igd"])
    with pytest.raises(ValueError, match="igd"):
        rep.values("RS", p.name, "obj_value")
    with pytest.raises(ValueError, match="one objective"):
        Report.load(make_exp(tmp_path / "single").run().output).values("PSO", "sphere3", "igd")


def test_several_objectives_follow_the_senses_and_keep_single_objective_keys(tmp_path):
    def run(problems, out):
        exp = Experiment([ypea.RandomSearch(pop_size=20)], problems, runs=1, max_nfe=200, seed=2, output=out)
        return exp.run().report()

    p = mo_problems()[0]
    q = ypea.Problem(p.vars, Negated(p.objective), vectorized=True, sense="max", n_obj=2, name=p.name,
                     info={"pareto_front": -p.info["pareto_front"]})
    a, b = (run([x], tmp_path / str(i)).records("RS", p.name)[0] for i, x in enumerate((p, q)))
    assert a["indicators"] == b["indicators"] and a["checkpoints"]["hypervolume"] == b["checkpoints"]["hypervolume"]
    # mixed senses: only the second objective is maximized
    flip = np.array([1.0, -1.0])
    mixed = ypea.Problem(p.vars, lambda sol: p.objective(sol) * flip, vectorized=True, sense=["min", "max"],
                         n_obj=2, name=p.name, info={"pareto_front": p.info["pareto_front"] * flip})
    c = run([mixed], tmp_path / "mixed").records("RS", p.name)[0]
    assert a["indicators"] == c["indicators"] and a["checkpoints"]["igd"] == c["checkpoints"]["igd"]
    # single objective runs have no indicators, and their keys do not mention them
    rec = run(make_problems()[:1], tmp_path / "s").records("RS", "sphere3")[0]
    assert "indicators" not in rec and "indicators" not in rec["settings"]
    # without max_nfe there are no checkpoints, but the final values are there
    exp = Experiment([ypea.RandomSearch(pop_size=20, max_iter=3)], [p], runs=2, seed=2)
    rep = exp.run().report()
    assert rep.records("RS", p.name)[0]["checkpoints"] is None and len(rep.values("RS", p.name)) == 2
    with pytest.raises(ValueError, match="checkpoints"):
        rep.curves("RS", p.name)


class Negated:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, sol):
        return -self.fn(sol)


def test_multi_objective_report_figures_and_html(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exp = Experiment([ypea.RandomSearch(pop_size=20), ypea.MOEAD(pop_size=20)], mo_problems()[:1], runs=2,
                     max_nfe=300, seed=0, output=tmp_path)
    rep = exp.run().report()
    ax = rep.plot_convergence(mo_problems()[0].name)
    assert ax.get_ylabel() == "IGD"
    plt.close("all")
    page = rep.save_html(metric="hypervolume").read_text("utf-8")
    assert "mean hypervolume" in page and page.count("<img") == 3


def test_runs_without_a_feasible_solution_count_as_worst():
    from ypea.experiment.tables import comparison_table

    samples = {"p": {"A": np.array([1.0, 2.0, 3.0]), "B": np.array([0.5, np.inf, 0.6])}}
    table = comparison_table(samples, ["A", "B"], ["p"], {"p": True}, test=None)
    b = table.data["describe"]["p"]["B"]
    assert (b["feasible"], b["runs"]) == (2, 3) and b["mean"] == pytest.approx(0.55)  # feasible runs only
    ranks = table.data["friedman"]["ranks"]
    assert ranks[1] > ranks[0]  # B had a run without a feasible solution, so it ranks last
    assert any(row[1]["text"] == "Feasible" and row[3]["text"] == "2 of 3" for row in table.rows)


def test_report_values_use_the_best_feasible_solution():
    from ypea.experiment import Report

    meta = {"algorithms": {"A": {}}, "problems": [{"name": "p", "sense": "min", "optimum": 1.0}]}

    def record(run, best, best_feasible):
        return {"label": "A", "problem": "p", "run": run,
                "result": {"best": best, "best_feasible": best_feasible}}

    records = [
        record(0, {"obj_value": 3.0, "violation": 0.0}, {"obj_value": 3.0, "violation": 0.0}),
        record(1, {"obj_value": 0.5, "violation": 2.0}, {"obj_value": 4.0, "violation": 0.0}),  # penalty
        record(2, {"obj_value": 0.2, "violation": 1.0}, None),  # never feasible
    ]
    values = Report(meta, records).values("A", "p")
    np.testing.assert_array_equal(values, [2.0, 3.0, np.inf])


def test_a_changed_model_is_not_confused_with_stored_runs(tmp_path):
    # the same problem name and output folder, but data the objective reads changes: the stored
    # runs must not be reused. A noisy objective must still resume.
    data = {"shift": 0.0, "noise": 0.0, "calls": 0}
    rng = np.random.default_rng(0)

    def objective(sol):
        data["calls"] += 1
        return float(np.sum((sol.x - data["shift"]) ** 2)) + data["noise"] * rng.random()

    def run():
        problem = ypea.Problem(ypea.Real("x", shape=2, lb=-1, ub=1), objective, name="p")
        Experiment({"RS": ypea.RandomSearch(pop_size=10)}, [problem], runs=1, max_nfe=50, seed=1,
                   output=tmp_path).run()

    run()
    data["calls"] = 0
    run()
    assert data["calls"] < 50  # resumed: only the few fingerprint evaluations
    data["shift"] = 0.5
    data["calls"] = 0
    run()
    assert data["calls"] >= 50  # the model changed, so the run was done again

    data["noise"] = 1.0  # a noisy objective: identified by its structure, so it resumes
    run()
    data["calls"] = 0
    run()
    assert data["calls"] < 50


def test_a_friedman_test_on_few_problems_carries_a_note():
    from ypea.experiment.tables import comparison_table

    rng = np.random.default_rng(0)
    few = {f"p{i}": {"A": rng.random(5), "B": rng.random(5) + 1} for i in range(3)}
    notes = comparison_table(few, ["A", "B"], list(few), dict.fromkeys(few, True), test=None).notes
    assert any("rough" in n for n in notes)
    many = {f"p{i}": {"A": rng.random(5), "B": rng.random(5) + 1} for i in range(10)}
    notes = comparison_table(many, ["A", "B"], list(many), dict.fromkeys(many, True), test=None).notes
    assert not any("rough" in n for n in notes)


def test_a12_matches_the_u_statistic_and_handles_ties_and_inf():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 8, 15).astype(float), rng.integers(2, 10, 12).astype(float)
    u = scipy_stats.mannwhitneyu(a, b).statistic  # pairs with a > b, ties count half
    assert stats.a12(a, b)[0] == pytest.approx(1 - u / (len(a) * len(b)))
    assert stats.a12(a, b, smaller_is_better=False)[0] == pytest.approx(u / (len(a) * len(b)))
    assert stats.a12([1, 1], [1, 1, 1]) == (0.5, "negligible")
    assert stats.a12([1, 2], [3, 4]) == (1.0, "large")
    assert stats.a12([3, 4], [1, 2]) == (0.0, "large")
    assert stats.a12([1, np.inf], [np.inf, np.inf])[0] == 0.75  # infinite values tie
    # the thresholds of Vargha and Delaney: 0.56, 0.64 and 0.71
    ones, zeros = [1.0] * 100, [0.0] * 100
    for wins, label in ((55, "negligible"), (56, "small"), (63, "small"), (64, "medium"), (71, "large")):
        a = zeros[:wins] + [2.0] * (100 - wins)
        assert stats.a12(a, ones[:1]) == (pytest.approx(wins / 100), label)
        assert stats.a12(ones[:1], a)[1] == label  # the same distance on the other side


def test_holm_by_hand_and_posthoc_unchanged():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == [1.0, 1.0]
    assert stats.holm([]) == []


def test_kruskal_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(5)
    samples = [rng.integers(0, 6, 9).astype(float), rng.normal(2, 1, 12), rng.normal(3, 1, 7)]
    ref = scipy_stats.kruskal(*samples)
    out = stats.kruskal(samples)
    assert out["h"] == pytest.approx(ref.statistic) and out["p"] == pytest.approx(ref.pvalue)
    assert stats.kruskal([[1, 1], [1, 1, 1]]) == {"h": 0.0, "p": 1.0}
    with pytest.raises(ValueError):
        stats.kruskal([[1, 2]])


def test_pairwise_table():
    pytest.importorskip("scipy")
    rng = np.random.default_rng(1)
    samples = {"A": rng.normal(0, 1, 20), "B": rng.normal(3, 1, 20), "C": rng.normal(0.1, 1, 20)}
    t = tables.pairwise_table(samples, ["A", "B", "C"], title="f1")
    assert t.header == ["A", "B", "p", "Holm p", "A12", "Effect", "Better"] and len(t.rows) == 3
    pairs = {(p["a"], p["b"]): p for p in t.data["pairs"]}
    assert pairs["A", "B"]["better"] == "A" and pairs["B", "C"]["better"] == "C"
    assert pairs["A", "C"]["better"] is None and pairs["A", "B"]["effect"] == "large"
    assert [p["holm"] for p in t.data["pairs"]] == pytest.approx(stats.holm([p["p"] for p in t.data["pairs"]]))
    assert "Kruskal-Wallis" in t.notes[0] and "no difference" in t.to_markdown()
    # larger is better: the same samples now favor B
    assert tables.pairwise_table(samples, ["A", "B"], smaller_is_better=False).data["pairs"][0]["better"] == "B"
    with pytest.raises(ValueError):
        tables.pairwise_table({"A": samples["A"], "B": np.array([])}, ["A", "B"])


def _target_report():
    meta = {"algorithms": {"A": {}, "B": {}},
            "problems": [{"name": "p", "sense": "min", "optimum": 1.0}, {"name": "q", "sense": "max", "optimum": None}]}

    def record(label, problem, run, nfe, values, total=100, old=False):
        result = {"nfe": total, "trace": {"nfe": nfe, "obj_value": values, "violation": [0.0] * len(nfe)}}
        if not old:
            result["feasible_trace"] = {"nfe": nfe, "obj_value": values}
        return {"label": label, "problem": problem, "run": run, "result": result}

    records = [
        record("A", "p", 0, [1, 10, 40], [9.0, 1.5, 1.05]),   # error 0.5 at 10, 0.05 at 40
        record("A", "p", 1, [1, 30], [5.0, 1.2]),             # error 0.2 at 30
        record("A", "p", 2, [1], [7.0], total=80),            # never
        record("B", "p", 0, [5], [1.0]),
        record("B", "p", 1, [2, 7], [3.0, 1.0], old=True),    # stored without the feasible trace
        record("B", "p", 2, [9], [0.6]),                      # below the optimum: the error is 0.4
        record("A", "q", 0, [1, 20], [2.0, 8.0]),
        record("B", "q", 0, [1], [3.0]),
    ]
    return Report(meta, records)


def test_evals_to_target_and_the_fixed_target_table():
    rep = _target_report()
    np.testing.assert_array_equal(rep.evals_to_target("A", "p", 0.5), [10, 30, np.inf])
    np.testing.assert_array_equal(rep.evals_to_target("A", "p", 0.1), [40, np.inf, np.inf])
    np.testing.assert_array_equal(rep.evals_to_target("B", "p", 0.0), [5, 7, np.inf])
    np.testing.assert_array_equal(rep.evals_to_target("A", "q", 8.0, metric="obj_value"), [20])  # maximization
    np.testing.assert_array_equal(rep.evals_to_target("B", "q", 8.0, metric="obj_value"), [np.inf])
    rep.zero_below = 0.45  # the error 0.4 now counts as 0
    np.testing.assert_array_equal(rep.evals_to_target("B", "p", 0.0), [5, 7, 9])
    rep.zero_below = None
    assert tables.expected_running_time([10, 30, np.inf], [100, 100, 80]) == (10 + 30 + 80) / 2
    assert tables.expected_running_time([np.inf], [100]) == np.inf
    t = rep.fixed_target({"p": 0.5, "q": 8.0})
    assert t.data["p"]["success"] == {"A": 2, "B": 3} and t.data["p"]["ert"] == {"A": 60.0, "B": 7.0}
    assert t.data["q"]["ert"] == {"A": 20.0, "B": np.inf}
    text = t.to_markdown()
    assert "2 of 3" in text and "**7**" in text and "n/a" in text and "Auger and Hansen" in text
    with pytest.raises(ValueError, match="no value"):
        rep.fixed_target({"p": 0.5})


def test_an_infeasible_point_does_not_reach_the_target():
    p = ypea.Problem(ypea.Real("x", shape=2, lb=-5, ub=5), lambda s: (float(np.sum(s.x**2)), 1.0 - s.x[0]),
                     name="shifted", optimum=1.0)  # x[0] >= 1, so the optimum is 1 at (1, 0)
    rep = Experiment({"DE": ypea.DE(pop_size=10)}, [p], runs=3, max_nfe=600, seed=1).run().report()
    hits = rep.evals_to_target("DE", "shifted", 1e-2)
    final = rep.values("DE", "shifted")
    assert np.array_equal(np.isfinite(hits), final <= 1e-2) and np.all(hits[np.isfinite(hits)] <= 600)
    # the unconstrained minimum 0 lies below the optimum, so only feasible points may count
    for r, h in zip(rep.records("DE", "shifted"), hits, strict=True):
        ft = r["result"]["feasible_trace"]
        first = [n for n, f in zip(ft["nfe"], ft["obj_value"], strict=True) if abs(f - 1.0) <= 1e-2]
        assert (first[0] if first else np.inf) == h
