# Memetic runs

Every population algorithm takes a local search with `local_search=`. Each newly evaluated
solution is improved, with probability `local_search_prob` (default 0.1), by a short run of that
algorithm of at most `local_search_nfe` evaluations (default 100). A better solution replaces it
in the population (Lamarckian). The local search counts its evaluations, including its start,
toward the run's budget, and the run's limits stop it too.

Use moves that differ from the population's own variation, or the local search undoes it. A
local search helps most where the population's own operators are weak, for example a GA that
searches the [0, 1] codes of a tour.

## Example

```python
import ypea

problem = ypea.problems.random_tsp(50, seed=2)

moves = {ypea.Permutation: ("inversion",)}
two_opt = ypea.HillClimbing(moves=moves, restart=False)

alg = ypea.GA(space="encoded", local_search=two_opt, local_search_nfe=500, max_nfe=50_000)
result = alg.solve(problem, seed=1)
print(result.summary())
```

```text
GA on random_tsp50
  best objective value: 870.115
  feasible: True (violation 0)
  evaluations: 50000, iterations: 11, time: 1.39 s, stopped by: max_nfe
```

The same GA without the local search ends near 1450 on this problem. With its native tour operators,
the default for a tour (`space="auto"`), GA alone reaches about 612, so on tours the native space
matters more than the local search.
