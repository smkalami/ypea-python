"""Minimize the sphere function with every single-objective algorithm of YPEA.

The classic algorithms use hand picked settings and iteration counts. The modern
baselines and reference methods get a budget of evaluations instead. Run it as

    python sphere_all.py [algorithm ...]

for example ``python sphere_all.py DE PSO``. Without names, every algorithm runs.
"""

import sys

import ypea

# vectorized=True: the objective gets the whole population at once (sol.x has shape (n, 20))
problem = ypea.Problem(
    ypea.Real("x", shape=20, lb=-10, ub=10),
    lambda sol: ypea.benchmarks.sphere(sol.x),
    vectorized=True,
    name="sphere",
)

algorithms = {
    "ABC": ypea.ABC(
        max_iter=100,
        pop_size=100,
        onlooker_count=20,
        max_acceleration=0.5,
    ),
    "ACOR": ypea.ACOR(
        max_iter=200,
        pop_size=10,
        sample_count=50,
        q=0.5,
        zeta=1,
    ),
    "BA": ypea.BA(
        max_iter=1000,
        pop_size=30,
        type="standard",
        selected_site_ratio=0.5,
        selected_site_bee_ratio=0.1,
        elite_site_ratio=0.4,
        elite_site_bee_ratio=2,
        dance_radius=0.1,
        dance_radius_damp=0.99,
    ),
    "BBO": ypea.BBO(
        max_iter=1000,
        pop_size=20,
        keep_rate=0.5,
        alpha=0.9,
        mutation_prob=0.1,
        mutation_step_size=0.2,
        mutation_step_size_damp=0.98,
    ),
    "CA": ypea.CA(
        max_iter=100,
        pop_size=50,
        influence_type=3,
        accept_rate=0.2,
        alpha=0.9,
    ),
    "CMAES": ypea.CMAES(max_iter=100, pop_size=200),
    "DE": ypea.DE(
        max_iter=1000,
        pop_size=20,
        beta_min=0.1,
        beta_max=0.9,
        crossover_prob=0.1,
    ),
    "FA": ypea.FA(
        max_iter=1000,
        pop_size=10,
        gamma=1,
        beta_base=2,
        alpha=0.2,
        alpha_damp=0.99,
        delta=0.05,
        m=2,
    ),
    "GA": ypea.GA(
        max_iter=1000,
        pop_size=100,
        crossover_prob=0.7,
        crossover_inflation=0.4,
        mutation_prob=0.3,
        mutation_rate=0.1,
        mutation_step_size=0.5,
        mutation_step_size_damp=0.99,
        selection="roulettewheel",
        selection_pressure=5,
    ),
    "HS": ypea.HS(
        max_iter=1000,
        pop_size=20,
        new_count=40,
        hmcr=0.95,
        par=0.1,
        fret_width=0.1,
        fret_width_damp=0.998,
    ),
    "ICA": ypea.ICA(
        max_iter=1000,
        pop_size=100,
        empire_count=10,
        selection_pressure=1,
        assimilation_coeff=1.5,
        revolution_prob=0.05,
        revolution_rate=0.1,
        revolution_step_size=0.1,
        revolution_step_size_damp=0.99,
        zeta=0.2,
    ),
    "IWO": ypea.IWO(
        max_iter=1000,
        pop_size=50,
        initial_pop_size=10,
        min_seed_count=0,
        max_seed_count=5,
        step_size=0.02,
    ),
    "PSO": ypea.PSO(
        max_iter=100,
        pop_size=100,
        w=0.5,
        wdamp=1,
        c1=1,
        c2=2,
        w_final=None,
        max_velocity=None,
    ),
    "SA": ypea.SA(
        max_iter=100,
        pop_size=5,
        max_sub_iter=10,
        move_count=15,
    ),
    "TLBO": ypea.TLBO(max_iter=1000, pop_size=30),
    # modern baselines and reference methods
    "JADE": ypea.JADE(max_nfe=20_000),
    "SHADE": ypea.SHADE(max_nfe=20_000),
    "LSHADE": ypea.LSHADE(max_nfe=20_000),
    "IPOPCMAES": ypea.IPOPCMAES(max_nfe=20_000),
    "NelderMead": ypea.NelderMead(max_nfe=2_000),
    "RandomSearch": ypea.RandomSearch(max_nfe=20_000),
}

# the names given on the command line, or every algorithm
names = sys.argv[1:]
if not names:
    names = list(algorithms)

for name in names:
    alg = algorithms[name]
    result = alg.solve(problem, seed=1)
    best = result.best.obj_value
    print(f"{alg.short_name:12s} best = {best:10.3e}   NFE = {result.nfe:6d}   time = {result.run_time:.2f} s")
