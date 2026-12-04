"""Graph coloring: the queen graphs of the DIMACS coloring benchmarks.

Color the vertices of a graph so that no two neighbors share a color, with as few colors as
possible. In the n by n queen graph the vertices are the squares of a chessboard, and two
squares are neighbors when a queen on one attacks the other (same row, column or diagonal).
queen6_6 needs 7 colors and queen8_8 needs 9 (the DIMACS coloring instances, and OEIS A088202).

The model fixes the number of colors k and minimizes the number of conflicts (edges whose ends
share a color). A coloring with 0 conflicts is a valid coloring with k colors. The search
starts from the colors of DSATUR, a greedy rule, and lowers k while tabu search still finds a
valid coloring.

    python examples/applications/graph_coloring.py            # color queen6_6 and queen8_8
    python examples/applications/graph_coloring.py out        # also save the colored boards in out/
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

import ypea

# the fewest colors each queen graph needs (its chromatic number)
CHROMATIC_NUMBER = {
    5: 5,
    6: 7,
    7: 7,
    8: 9,
    9: 10,
}


def queen_graph(n):
    """The edges of the n by n queen graph, as an (edges, 2) array. Square r * n + c is row r, column c."""
    edges = []
    for a in range(n * n):
        for b in range(a + 1, n * n):
            row_a, col_a = divmod(a, n)
            row_b, col_b = divmod(b, n)
            same_line = row_a == row_b or col_a == col_b
            same_diagonal = abs(row_a - row_b) == abs(col_a - col_b)
            if same_line or same_diagonal:
                edges.append((a, b))
    return np.array(edges)


def conflicts(sol, edges):
    """The number of edges whose two ends have the same color, for a batch of colorings."""
    color = sol.color
    same = color[..., edges[:, 0]] == color[..., edges[:, 1]]
    return np.sum(same, axis=-1)


def make_problem(n, k):
    """Color the n by n queen graph with k colors, with as few conflicts as possible."""
    edges = queen_graph(n)
    return ypea.Problem(
        ypea.Integer("color", n * n, lb=0, ub=k - 1),
        partial(conflicts, edges=edges),
        vectorized=True,
        name=f"queen{n}_{n}, {k} colors",
        optimum=0,
        info={"n": n, "k": k, "edges": edges},
    )


def dsatur(n_vertices, edges):
    """DSATUR (Brelaz 1979): color the vertex with the most distinct neighbor colors next.

    Ties go to the vertex with the most neighbors, then to the lowest number. Each vertex
    gets the lowest color its neighbors do not use.
    """
    neighbors = []
    for _ in range(n_vertices):
        neighbors.append([])
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)

    color = np.full(n_vertices, -1)
    for _ in range(n_vertices):
        best, best_key = None, None
        for v in range(n_vertices):
            if color[v] >= 0:
                continue
            neighbor_colors = set(color[neighbors[v]]) - {-1}
            key = (len(neighbor_colors), len(neighbors[v]))
            if best is None or key > best_key:
                best, best_key = v, key
        used = set(color[neighbors[best]])
        c = 0
        while c in used:
            c += 1
        color[best] = c
    return color


def tabu_search(max_nfe):
    # only moves that recolor one vertex (as in TabuCol), and a tabu tenure shorter than the default (7, 20)
    return ypea.TabuSearch(
        moves={"color": ["reset"]},
        tenure=(2, 10),
        max_nfe=max_nfe,
        target=0,
    )


def fewest_colors(n, max_nfe, seed=1):
    """Start from the colors of DSATUR and lower k while tabu search finds a coloring without conflicts.

    It stops at the known chromatic number, since no valid coloring with fewer colors exists.
    """
    edges = queen_graph(n)
    k = int(dsatur(n * n, edges).max()) + 1
    best = None
    while k > CHROMATIC_NUMBER[n]:
        result = tabu_search(max_nfe).solve(make_problem(n, k - 1), seed=seed)
        if result.best.obj_value > 0:
            break
        k -= 1
        best = result
    return k, best


def plot_coloring(problem, result):
    """The board with each square in its color, and a red outline on squares in conflict."""
    import matplotlib.pyplot as plt

    n, k, edges = problem.info["n"], problem.info["k"], problem.info["edges"]
    color = result.best.solution.color
    bad = np.zeros(n * n, dtype=bool)
    for a, b in edges:
        if color[a] == color[b]:
            bad[a] = bad[b] = True

    palette = plt.colormaps["tab10"] if k <= 10 else plt.colormaps["tab20"]
    fig, ax = plt.subplots(figsize=(0.55 * n + 1, 0.55 * n + 1))
    for v in range(n * n):
        row, col = divmod(v, n)
        edge = "red" if bad[v] else "white"
        fill = palette(color[v] % palette.N)
        ax.add_patch(plt.Rectangle((col, n - 1 - row), 1, 1, facecolor=fill, edgecolor=edge, linewidth=2))
        brightness = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
        text_color = "black" if brightness > 0.5 else "white"
        ax.text(col + 0.5, n - 0.5 - row, str(color[v] + 1), ha="center", va="center", fontsize=11, color=text_color)
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"queen{n}_{n}: {k} colors, {result.best.obj_value:g} conflicts")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None

    for n in (6, 8):
        greedy = int(dsatur(n * n, queen_graph(n)).max()) + 1
        k, result = fewest_colors(n, max_nfe=1_000_000, seed=6)
        print(f"queen{n}_{n}: DSATUR {greedy} colors, tabu search {k} colors, chromatic number {CHROMATIC_NUMBER[n]}")
        if out is not None and result is not None:
            out.mkdir(parents=True, exist_ok=True)
            fig = plot_coloring(make_problem(n, k), result)
            fig.savefig(out / f"queen{n}_{n}.png")
