# Algorithms

Every algorithm is a class that takes its settings as keyword arguments and has a `solve(problem, seed=None)` method that returns a `Result`. Each page gives the method, every setting with its default, and the references.

Every algorithm also takes the [common settings](../guide/algorithms.md#common-settings): `max_iter`, `pop_size`, `max_nfe`, `target`, `max_time` and `display`. `target` has no effect with several objectives. Stopping rules, seeds and advice on choosing an algorithm are in the guide page [Algorithms](../guide/algorithms.md).

The single-objective pages run the algorithm with its defaults and 20 000 evaluations on the sphere function in 20 dimensions, and show the printed summary. Their figure shows the current solutions on the Rastrigin function in two dimensions (seed 1) after 1, 5, 20 and 50 iterations, with a cross at the global minimum, and the error of the best solution against the evaluations on the right. On a multi-objective page, the example measures the IGD of the front, and the figure shows the front found on ZDT1 with 10 variables after 10 000 evaluations (seed 1), with the true front in gray.

In the tables, n is the number of codes of the problem (the number of real variables for a continuous problem).

<figure markdown="span">
  ![Convergence of six algorithms on Rastrigin](../assets/figures/convergence-many.svg)
  <figcaption>Six algorithms with default settings on Rastrigin in 10 dimensions (20 000 evaluations, seed 1). One run says little, so compare algorithms with the experiment runner.</figcaption>
</figure>

## Single objective

The classic metaheuristics.

| Class | Algorithm | Default population |
|---|---|---|
| [`ABC`](abc.md) | Artificial Bee Colony | 100 |
| [`ACOR`](acor.md) | Ant Colony Optimization for Continuous Domains | 100 |
| [`BA`](ba.md) | Bees Algorithm | 100 |
| [`BBO`](bbo.md) | Biogeography-based Optimization | 100 |
| [`CA`](ca.md) | Cultural Algorithm | 100 |
| [`CMAES`](cmaes.md) | Covariance Matrix Adaptation Evolution Strategy | 4 + floor(3 ln n) |
| [`DE`](de.md) | Differential Evolution | 100 |
| [`FA`](fa.md) | Firefly Algorithm | 100 |
| [`GA`](ga.md) | Genetic Algorithm | 100 |
| [`HS`](hs.md) | Harmony Search | 10 |
| [`ICA`](ica.md) | Imperialist Competitive Algorithm | 100 |
| [`IWO`](iwo.md) | Invasive Weed Optimization | 20 |
| [`PSO`](pso.md) | Particle Swarm Optimization | 100 |
| [`SA`](sa.md) | Simulated Annealing | 10 |
| [`TLBO`](tlbo.md) | Teaching-Learning-Based Optimization | 100 |

## Modern baselines and reference methods

Four modern baselines for benchmark studies and two reference methods.

| Class | Algorithm | Default population |
|---|---|---|
| [`JADE`](jade.md) | Adaptive Differential Evolution with Optional External Archive | 100 |
| [`SHADE`](shade.md) | Success History based Adaptive Differential Evolution | 100 |
| [`LSHADE`](lshade.md) | Success History based Adaptive Differential Evolution with Linear Population Size Reduction | 18 n, falling to 4 |
| [`IPOPCMAES`](ipop-cmaes.md) | CMA-ES with Restarts and Increasing Population Size | 4 + floor(3 ln n), doubled at each restart |
| [`NelderMead`](nelder-mead.md) | Nelder-Mead Simplex | n + 1 vertices |
| [`RandomSearch`](random-search.md) | Random Search | 100 |

## Multiple objectives

See [Multiple objectives](../guide/multi-objective.md). In the table, H is the number of reference points.

| Class | Algorithm | Default population |
|---|---|---|
| [`NSGAII`](nsga2.md) | Non-dominated Sorting Genetic Algorithm II | 100 |
| [`NSGAIII`](nsga3.md) | Non-dominated Sorting Genetic Algorithm III | the smallest multiple of 4 at least H |
| [`MOEAD`](moead.md) | Multiobjective Evolutionary Algorithm Based on Decomposition | the largest Das and Dennis lattice with at most 100 points |
| [`MOPSO`](mopso.md) | Multi-Objective Particle Swarm Optimization | 100 |
| [`SPEA2`](spea2.md) | Strength Pareto Evolutionary Algorithm 2 | 100, archive 100 |
