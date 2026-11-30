# Ant colony optimization

`AntSystem`, `AntColonySystem` and `MaxMinAntSystem` build each solution step by step. A step picks one choice with probability proportional to tau^alpha eta^beta, where tau is the pheromone of the choice and eta its heuristic value. Good solutions add pheromone to their choices, and evaporation removes some of it everywhere.

They build discrete values directly, so they solve problems with these variable types:

| Type | Pheromone | One step |
|---|---|---|
| Permutation, Selection | item j right after item i (`pheromone="successor"`, the default) or item at position (`"position"`) | add an unused item |
| Integer, Binary | value of each component | pick a value for every component |
| BinarySelection | item | add an unused item, k times |
| Partition, BinaryPartition | group of each item | pick a group for every item |

Real and FixedSum variables raise an error. Use [ACOR](acor.md) for continuous problems.

## Shared settings

::: ypea.algorithms.aco.AntColony
    options:
      show_root_heading: false
      members: false

## Choosing the pheromone

- Tours and routes: `pheromone="successor"`. With `tour=True` the ants close the tour and trails are symmetric, as in the book. The default `tour=False` also suits open sequences, where the first item matters.
- Assignment and scheduling (QAP, item to slot): `pheromone="position"`. Each ant fills the positions in a random order (`order="random"`).
- The heuristic has the shape of the pheromone table, for example `1 / distance` for a tour, or for a knapsack (Binary) an (n, 2) array: the mean value to weight ratio for leaving an item out, and the item's own ratio for taking it. Without it, eta is 1 everywhere and the ants are much slower to find good solutions. To run one algorithm on several problems, as in an experiment, pass a function that takes the problem and returns the dict.
