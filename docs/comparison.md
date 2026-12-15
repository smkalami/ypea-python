# Comparison with other libraries

Several open source libraries offer metaheuristics. Each has its own focus:

- [pymoo](https://pymoo.org/): multi-objective optimization, with many evolutionary algorithms, operators for real, integer, binary and permutation variables, and tools for visualization and decision making.
- [DEAP](https://github.com/DEAP/deap): a framework for building evolutionary algorithms from parts. The user defines the individual, the operators and the loop, which gives great flexibility but little out of the box.
- [jMetalPy](https://github.com/jMetal/jMetalPy): the design of the Java framework jMetal in Python, with a strong focus on multi-objective algorithms and their analysis.
- [MEALPY](https://github.com/thieu1995/mealpy): a large number of recent population based metaheuristics behind one interface, mainly for continuous problems.
- [Nevergrad](https://github.com/facebookresearch/nevergrad): derivative free optimizers with automatic algorithm selection, aimed at machine learning and noisy problems.
- [PlatEMO](https://github.com/BIMK/PlatEMO): a platform for evolutionary multi-objective optimization with a graphical interface and a large set of algorithms and test problems.

YPEA differs in two main ways. The problem model is the same for every algorithm, and almost every algorithm accepts every variable type through the encoding in [0, 1] (see [Problems and variables](guide/problems.md)), with native operators as an option. It also covers continuous methods, multi-objective methods, local search and ant colony methods for combinatorial problems in one interface.

The table was checked against each library's source code and documentation at pymoo 0.6.2, DEAP 1.4.4, jMetalPy 1.10.0, MEALPY 3.0.3, Nevergrad 1.0.12 and PlatEMO 4.17 (December 2026). Libraries change, so newer versions may do more. "Partial" means that only some algorithms support the feature, that only one of its two parts is present, or that it is shown only as an example.

| Feature | YPEA | pymoo | DEAP | jMetalPy | MEALPY | Nevergrad | PlatEMO |
|---|---|---|---|---|---|---|---|
| One model for all algorithms | partial (1) | partial | partial | partial | yes | yes | partial |
| Permutation and partition variables | yes | partial | partial | partial | partial | partial | partial |
| Mixed variable types in one problem | yes | partial | partial | partial | yes | yes | partial |
| Constraint handling | yes | yes | yes | yes (2) | no | yes | yes |
| Multi-objective algorithms | yes | yes | yes | yes | no | yes | yes |
| Local search and ant colony methods | yes | partial | no | partial | partial | partial | yes |
| Hybrids (memetic, sequences) | yes | partial | no | no | partial | partial | partial |
| Experiment runner and statistics | yes | no | no | yes | partial | yes | yes (3) |
| Parameter tuning | partial (4) | yes | no | no | yes | no | no |

1. Every algorithm except the three ant colony methods ([AS, ACS and MMAS](algorithms/ant-colony.md)) and [GRASP](algorithms/grasp.md), which build discrete solutions and reject real and fixed sum variables.
2. Needs a comparator other than the default.
3. The statistical tests need an extra toolbox.
4. The tuner takes training problems with one objective only.

If a cell is wrong or out of date, please [open an issue](https://github.com/smkalami/ypea-python/issues).
