"""Make the figures of the documentation from real runs (fixed seeds).

Run from the project root, with matplotlib installed:

    python docs/figures/make_figures.py            # every figure
    python docs/figures/make_figures.py tsp front  # only these

The figures go to docs/assets/figures/. They are committed, so building the docs does not
need matplotlib. Small budgets and one process keep it quick and light on memory.

For print copies in other fonts, set FIGURE_OUT to another folder (so the docs SVGs stay as
they are), FIGURE_PDF to the folder for the PDFs, and FIGURE_FONTS to the font files to use,
separated by the path separator: the first one sets the text font and a monospaced one the
code font.
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

import ypea  # noqa: E402
from ypea import benchmarks as B  # noqa: E402
from ypea import problems as P  # noqa: E402

OUT = Path(os.environ.get("FIGURE_OUT", Path(__file__).resolve().parent.parent / "assets" / "figures"))
plt.rcParams.update({
    "svg.hashsalt": "ypea", "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 10, "legend.fontsize": 9, "figure.dpi": 100, "pdf.fonttype": 42,
})
if os.environ.get("FIGURE_FONTS"):
    families = []
    for font_file in os.environ["FIGURE_FONTS"].split(os.pathsep):
        font_manager.fontManager.addfont(font_file)
        families.append(font_manager.FontProperties(fname=font_file).get_name())
    plt.rcParams["font.family"] = families[0]
    plt.rcParams["font.monospace"] = [name for name in families if "Mono" in name]
FIGURES = {}


def figure(func):
    FIGURES[func.__name__] = func
    return func


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    # no dates or creator tags, so the files only change when the figure does
    svg = {"Date": None, "Creator": None, "Format": None, "Type": None}
    meta = svg if name.endswith(".svg") else {"Software": None}
    fig.savefig(path, bbox_inches="tight", dpi=110, metadata=meta)
    if os.environ.get("FIGURE_PREVIEW"):  # PNG copies to look at, in a folder of your choice
        fig.savefig(Path(os.environ["FIGURE_PREVIEW"]) / (path.stem + ".png"), bbox_inches="tight", dpi=80)
    if os.environ.get("FIGURE_PDF"):  # PDF copies for print, in a folder of your choice
        fig.savefig(Path(os.environ["FIGURE_PDF"]) / (path.stem + ".pdf"), bbox_inches="tight",
                    metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)
    print(path.name, f"{path.stat().st_size / 1024:.0f} KB")


# ---------------------------------------------------------------- problems and encoding

@figure
def encoding():
    """Overview: a random code for seven variable types, what each type does with it, and the value."""
    rng = np.random.default_rng(3)
    rows = [
        (ypea.Real("x", 4, -5, 5), "Real, -5 to 5", "scale"),
        (ypea.Integer("k", 4, 0, 9), "Integer, 0 to 9", "equal bins"),
        (ypea.Binary("b", 4), "Binary", "below 0.5 or not"),
        (ypea.Permutation("p", 5), "Permutation of 5", "sort"),
        (ypea.Selection("s", 6, 3), "Selection, 3 of 6", "sort, take first 3"),
        (ypea.Partition("q", 6, 2), "Partition, 6 items\ninto 2 groups", "sort, cut at separator"),
        (ypea.FixedSum("w", 4), "FixedSum, total 1", "divide by the sum"),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(-len(rows) + 0.4, 1.1)
    ax.axis("off")
    cmap = plt.get_cmap("Blues")
    ax.text(0, 0.75, "Variable", weight="bold")
    ax.text(2.0, 0.75, "Codes in [0, 1]", weight="bold")
    ax.text(7.6, 0.75, "Decoded value", weight="bold")
    for i, (var, label, operation) in enumerate(rows):
        y = -i
        if isinstance(var, ypea.FixedSum):  # codes whose shares are easy to check: 0.1, 0.2, 0.3, 0.4
            code = np.array([[0.2, 0.4, 0.6, 0.8]])
        else:
            code = rng.random((1, var.code_size)).round(2)
        value = var.decode(code)
        ax.text(0, y, label, va="center", fontsize=9)
        for j, c in enumerate(code[0]):
            x0 = 2.0 + j * 0.52
            separator = isinstance(var, ypea.Partition) and j >= var.n
            fill = SEPARATOR if separator else cmap(0.15 + 0.7 * c)
            ax.add_patch(plt.Rectangle((x0, y - 0.3), 0.48, 0.6, facecolor=fill))
            ax.text(x0 + 0.24, y, f"{c:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if c > 0.55 or separator else "black")
            if separator:
                ax.text(x0 + 0.24, y - 0.33, "separator", ha="center", va="top", fontsize=7.5, color=INK)
        x_end = 2.0 + var.code_size * 0.52 + 0.05
        ax.annotate("", (7.45, y), (x_end, y), arrowprops={"arrowstyle": "->", "color": "0.55"})
        ax.text((x_end + 7.45) / 2, y + 0.1, operation, ha="center", va="bottom", fontsize=8, color=INK,
                style="italic")
        ax.text(7.6, y, _show(value), va="center", family="monospace", fontsize=9)
    save(fig, "encoding.svg")


def _show(value):
    if isinstance(value, list):  # partition: one list of groups per row
        return "[" + ", ".join("[" + ", ".join(map(str, g)) + "]" for g in value[0]) + "]"
    v = np.asarray(value[0])
    if v.dtype.kind == "f":
        return "[" + ", ".join(f"{a:.2f}" for a in v) + "]"
    return "[" + ", ".join(map(str, v)) + "]"


# ---------------------------------------------------------------- how each type decodes

# Each item keeps its color from its code to its decoded value, so the reader can follow it.
ITEM_COLORS = plt.get_cmap("tab10").colors
SEPARATOR = "0.25"
INK = "0.25"


# the codes of the examples on the Problems page, so each figure matches the printed output
CODES = np.array([[0.7, 0.1, 0.4, 0.9, 0.2]])


def _chip(ax, x, y, color, top, bottom=None, faded=False, w=0.8, h=0.62, size=9):
    """A colored chip with a text inside and an optional label under it."""
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color, edgecolor="white",
                               linewidth=1.5, alpha=0.25 if faded else 1.0))
    ax.text(x, y, top, ha="center", va="center", fontsize=size, color=INK if faded else "white",
            weight="bold")
    if bottom is not None:
        ax.text(x, y - h / 2 - 0.16, bottom, ha="center", va="top", fontsize=8.5, color=INK)


def _row_label(ax, x, y, text):
    ax.text(x, y, text, ha="right", va="center", fontsize=9, color=INK)


def _sorted_rows(ax, codes, colors, names, tags, y_top=2.0, y_bottom=0.0, faded=None,
                 bottom_label="sorted\nby code"):
    """Draw the chips in code order on top and in sorted order below, linked by lines.

    The top chips show the codes. The sorted chips show each item's tag (its index), with its code
    under it, so the sorted row reads as the decoded order.
    """
    order = np.argsort(codes, kind="stable")
    n = len(codes)
    for i in range(n):
        _chip(ax, i, y_top, colors[i], f"{codes[i]:.2f}", names[i])
    for pos, i in enumerate(order):
        _chip(ax, pos, y_bottom, colors[i], tags[i], f"{codes[i]:.2f}",
              faded=faded is not None and faded[pos], size=11)
        ax.plot([i, pos], [y_top - 0.78, y_bottom + 0.34], color=colors[i], linewidth=1.3, alpha=0.7)
    _row_label(ax, -0.65, y_top, "codes")
    _row_label(ax, -0.65, y_bottom, bottom_label)
    return order


def _frame(ax, n, y_min, y_max):
    ax.set_xlim(-1.75, n - 0.45)
    ax.set_ylim(y_min, y_max)
    ax.axis("off")


def _number_line(ax, y, lo, hi, ticks, labels, title, label_gap=0.2):
    ax.plot([0, 10], [y, y], color=INK, linewidth=1)
    for t, lab in zip(ticks, labels, strict=True):
        x = 10 * (t - lo) / (hi - lo)
        ax.plot([x, x], [y - 0.08, y + 0.08], color=INK, linewidth=1)
        ax.text(x, y - label_gap, lab, ha="center", va="top", fontsize=8.5, color=INK)
    ax.text(-0.4, y, title, ha="right", va="center", fontsize=9, color=INK)


def _dot(ax, x, y, j):
    """A marker in item j's color with the item index inside."""
    ax.plot(x, y, "o", color=ITEM_COLORS[j], markersize=15)
    ax.text(x, y, str(j), ha="center", va="center", fontsize=8.5, color="white", weight="bold")


@figure
def encode_real():
    """Real: each code is scaled from [0, 1] to [lb, ub]."""
    var = ypea.Real("x", shape=5, lb=-10, ub=10)
    code = CODES
    value = var.decode(code)[0]
    fig, ax = plt.subplots(figsize=(8, 2.5))
    _number_line(ax, 1.6, 0, 1, [0, 0.5, 1], ["0", "0.5", "1"], "code in [0, 1]")
    _number_line(ax, 0.2, -10, 10, [-10, 0, 10], ["lb = -10", "0", "ub = 10"], "value in [lb, ub]",
                 label_gap=0.55)
    for j in range(5):
        xc, xv = 10 * code[0, j], 10 * (value[j] + 10) / 20
        ax.plot([xc, xv], [1.6, 0.2], color=ITEM_COLORS[j], linewidth=1.3, alpha=0.7)
        _dot(ax, xc, 1.6, j)
        _dot(ax, xv, 0.2, j)
        ax.text(xc, 1.85, f"{code[0, j]:.2f}", ha="center", fontsize=8.5, color=INK)
        ax.text(xv, -0.05, f"{value[j]:.0f}", ha="center", va="top", fontsize=8.5, color=INK, weight="bold")
    ax.set_xlim(-3.2, 10.5)
    ax.set_ylim(-0.75, 2.15)
    ax.axis("off")
    save(fig, "encode-real.svg")


def _binned(var, title, name, bin_labels=None):
    """Codes fall into equal bins of [0, 1]; each item's value is its bin, listed in item order below."""
    code = CODES[0]
    value = var.decode(CODES)[0]
    lb, ub = int(var.lb[0]), int(var.ub[0])
    width = ub - lb + 1
    fig, ax = plt.subplots(figsize=(8, 3.0))
    y_strip = 2.0
    for b in range(width):
        ax.add_patch(plt.Rectangle((10 * b / width, y_strip - 0.45), 10 / width, 0.9,
                                   facecolor="0.93" if b % 2 else "0.86", edgecolor="white"))
        label = bin_labels[b] if bin_labels else str(lb + b)
        ax.text(10 * (b + 0.5) / width, y_strip + 0.25, label, ha="center", va="center", fontsize=9.5,
                color="0.45", weight="bold")
    ax.text(0, y_strip - 0.55, "0", ha="center", va="top", fontsize=8.5, color=INK)
    ax.text(10, y_strip - 0.55, "1", ha="center", va="top", fontsize=8.5, color=INK)
    _row_label(ax, -0.3, y_strip, "code in [0, 1],\ncut into bins")
    for j in range(5):
        x_code = 10 * code[j]
        x_cell = 1 + 2 * j
        ax.plot([x_code, x_code], [y_strip - 0.45, y_strip - 0.17], color=ITEM_COLORS[j], linewidth=1.3)
        ax.plot([x_code, x_cell], [y_strip - 0.45, 0.35], color=ITEM_COLORS[j], linewidth=1.3, alpha=0.6)
        _dot(ax, x_code, y_strip - 0.17, j)
        ax.text(x_code, y_strip + 0.55, f"{code[j]:.2f}", ha="center", va="bottom", fontsize=8.5,
                color=INK)
        _chip(ax, x_cell, 0, ITEM_COLORS[j], str(value[j]), f"item {j}", w=1.2, size=11)
    _row_label(ax, -0.3, 0, "value of\neach item")
    ax.text(-2.9, 3.25, title, fontsize=9, family="monospace", color=INK)
    ax.set_xlim(-2.9, 10.3)
    ax.set_ylim(-0.75, 3.45)
    ax.axis("off")
    save(fig, name)


@figure
def encode_integer():
    """Integer: [0, 1] is cut into equal bins, one per value."""
    _binned(ypea.Integer("n", shape=5, lb=1, ub=6), "Integer('n', shape=5, lb=1, ub=6)", "encode-integer.svg")


@figure
def encode_binary():
    """Binary: two bins, so a code below 0.5 gives 0 and a code of 0.5 or more gives 1."""
    _binned(ypea.Binary("b", shape=5), "Binary('b', shape=5)", "encode-binary.svg",
            ["0   (code < 0.5)", "1   (code ≥ 0.5)"])


ITEM_NAMES = [f"item {i}" for i in range(5)]
ITEM_TAGS = [str(i) for i in range(5)]


@figure
def encode_permutation():
    """Permutation: sorting the codes gives the order of the items."""
    fig, ax = plt.subplots(figsize=(8, 2.7))
    _sorted_rows(ax, CODES[0], ITEM_COLORS, ITEM_NAMES, ITEM_TAGS, bottom_label="sorted by code:\nthe permutation")
    _frame(ax, 5, -0.75, 2.75)
    save(fig, "encode-permutation.svg")


def _first_k_bracket(ax, k, y, text, beside=False):
    ax.plot([-0.45, -0.45, k - 0.55, k - 0.55], [y + 0.1, y, y, y + 0.1], color=INK, linewidth=1.2)
    if beside:
        ax.text(k - 0.4, y, text, ha="left", va="center", fontsize=9, color=INK)
    else:
        ax.text((k - 1) / 2, y - 0.12, text, ha="center", va="top", fontsize=9, color=INK)


@figure
def encode_selection():
    """Selection: the items of the k smallest codes, in sorted order."""
    n, k = 5, 2
    chosen = ypea.Selection("s", n, k).decode(CODES)[0]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    faded = [pos >= k for pos in range(n)]
    _sorted_rows(ax, CODES[0], ITEM_COLORS, ITEM_NAMES, ITEM_TAGS, faded=faded)
    _first_k_bracket(ax, k, -0.78, f"the {k} smallest codes\ns = [" + ", ".join(map(str, chosen)) + "]")
    _frame(ax, n, -1.6, 2.75)
    save(fig, "encode-selection.svg")


@figure
def encode_binary_selection():
    """BinarySelection: the same choice as Selection, as a 0/1 mask in item order."""
    n, k = 5, 2
    mask = ypea.BinarySelection("m", n, k).decode(CODES)[0]
    fig, ax = plt.subplots(figsize=(8, 4.1))
    faded = [pos >= k for pos in range(n)]
    order = _sorted_rows(ax, CODES[0], ITEM_COLORS, ITEM_NAMES, ITEM_TAGS, y_top=4.0, y_bottom=2.0,
                         faded=faded)
    _first_k_bracket(ax, k, 1.05, f"the {k} smallest codes", beside=True)
    for pos in range(k):
        i = order[pos]
        ax.plot([pos, i], [0.98, 0.34], color=ITEM_COLORS[i], linewidth=1.3, alpha=0.7)
    for i in range(n):
        color = ITEM_COLORS[i] if mask[i] else "0.88"
        _chip(ax, i, 0, color, str(mask[i]), f"item {i}", size=11)
        if not mask[i]:
            ax.texts[-2].set_color(INK)
    _row_label(ax, -0.65, 0, "mask m,\nitem order")
    _frame(ax, n, -0.75, 4.75)
    save(fig, "encode-binary-selection.svg")


@figure
def encode_partition():
    """Partition: items and k - 1 separators are sorted together, and the separators cut the order."""
    n, k = 4, 2
    var = ypea.Partition("g", n, k)
    groups = var.decode(CODES)[0]
    m = var.code_size
    fig, ax = plt.subplots(figsize=(8, 3.4))
    colors = list(ITEM_COLORS[:n]) + [SEPARATOR] * (k - 1)
    names = ITEM_NAMES[:n] + ["separator"] * (k - 1)
    tags = ITEM_TAGS[:n] + ["cut"] * (k - 1)
    order = _sorted_rows(ax, CODES[0], colors, names, tags)
    start = 0
    for g in range(k):
        stop = start + len(groups[g])
        if stop > start:
            ax.plot([start - 0.45, start - 0.45, stop - 0.55, stop - 0.55], [-0.68, -0.8, -0.8, -0.68],
                    color=INK, linewidth=1.2)
        text = f"group {g}: [" + ", ".join(map(str, groups[g])) + "]"
        ax.text((start + stop - 1) / 2, -0.92, text, ha="center", va="top", fontsize=9.5, color=INK)
        start = stop + 1
    for pos, i in enumerate(order):
        if i >= n:  # a separator: a cut line through its place in the sorted order
            ax.plot([pos, pos], [-0.62, -1.3], color=SEPARATOR, linewidth=1.2, linestyle=(0, (3, 2)))
    _frame(ax, m, -1.4, 2.75)
    save(fig, "encode-partition.svg")


@figure
def encode_binary_partition():
    """BinaryPartition: the same groups as Partition, as a (k, n) matrix with a 1 where an item is in a group."""
    n, k = 4, 2
    matrix = ypea.BinaryPartition("g", n, k).decode(CODES)[0]
    groups = ypea.Partition("g", n, k).decode(CODES)[0]
    fig, ax = plt.subplots(figsize=(6, 1.9))
    for g in range(k):
        y = (k - 1 - g) * 0.85
        for i in range(n):
            color = ITEM_COLORS[i] if matrix[g, i] else "0.9"
            _chip(ax, i, y, color, str(matrix[g, i]), size=11)
            if not matrix[g, i]:
                ax.texts[-1].set_color(INK)
        _row_label(ax, -0.65, y, f"group {g}")
        ax.text(n - 0.3, y, "= [" + ", ".join(map(str, groups[g])) + "]", va="center", fontsize=9, color=INK)
    for i in range(n):
        ax.text(i, 1.3, f"item {i}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xlim(-1.75, n + 1.2)
    ax.set_ylim(-0.45, 1.6)
    ax.axis("off")
    save(fig, "encode-binary-partition.svg")


@figure
def encode_fixed_sum():
    """FixedSum: the codes are scaled so that they add up to the target."""
    target = 1
    var = ypea.FixedSum("w", shape=5, target=target)
    code = CODES
    value = var.decode(code)[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 2.6), gridspec_kw={"width_ratios": [1, 2.2], "wspace": 0.45})
    for j in range(5):
        a.bar(j, code[0, j], color=ITEM_COLORS[j], width=0.7)
        a.text(j, code[0, j] + 0.03, f"{code[0, j]:.1f}", ha="center", fontsize=8.5, color=INK)
    a.set_ylim(0, 1.15)
    a.set_xticks(range(5), ITEM_TAGS, fontsize=8.5, color=INK)
    a.tick_params(length=0)
    a.set_yticks([0, 1])
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    a.set_title(f"codes, sum {code.sum():.1f}", fontsize=9, color=INK)
    left = 0.0
    for j in range(5):
        b.barh(0, value[j], left=left, color=ITEM_COLORS[j], height=0.5, edgecolor="white")
        middle = left + value[j] / 2
        if value[j] >= 0.1 * target:
            b.text(middle, 0, f"{value[j]:.3f}", ha="center", va="center", fontsize=9, color="white", weight="bold")
        else:  # too narrow for its label: write it above, with a short leader line
            b.plot([middle, middle], [0.25, 0.42], color=INK, linewidth=0.8)
            b.text(middle, 0.44, f"{value[j]:.3f}", ha="center", va="bottom", fontsize=9, color=INK, weight="bold")
        left += value[j]
    b.set_xlim(0, target)
    b.set_ylim(-0.35, 0.75)
    b.set_xticks([0, target])
    b.set_yticks([])
    for side in ("top", "right", "left"):
        b.spines[side].set_visible(False)
    b.set_title(f"values: shares of target {target} (rounded)", fontsize=9, color=INK)
    fig.text(0.375, 0.45, f"÷ {code.sum():.1f}\n→", ha="center", va="center", fontsize=11, color=INK)
    save(fig, "encode-fixed-sum.svg")


@figure
def structure_example():
    """Convergence of the getting started example (GA on a circle TSP)."""
    problem = P.circle_tsp(20, seed=1)
    result = ypea.GA(max_nfe=20_000, space="native").solve(problem, seed=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
    ypea.plot.convergence(result, log=False, ax=a)
    a.set_ylabel("Best tour length")
    a.set_title("Best tour length found so far")
    nfe, best = result.history.trace_nfe, result.history.trace_obj_value
    first = int(np.argmax(np.isclose(best, problem.optimum)))  # the first improvement that reached the optimum
    if np.isclose(best[first], problem.optimum):
        a.plot(nfe[first], best[first], "o", color="C3", markersize=6)
        a.annotate(f"optimum {best[first]:.2f} reached at {nfe[first]:,} evaluations", (nfe[first], best[first]),
                   (0.6 * result.nfe, best[first] + 0.3 * (best[0] - best[first])), ha="center", fontsize=9,
                   arrowprops={"arrowstyle": "->", "color": "0.4"})
    P.plot_tour(problem, result, ax=b)
    b.set_title(f"Best tour through {problem.vars[0].n} cities, length {result.best.obj_value:.2f}")
    b.set_aspect("equal")
    b.set_xticks([])
    b.set_yticks([])
    save(fig, "getting-started-tsp.svg")


# ---------------------------------------------------------------- results and plots

def _rastrigin10():
    return ypea.Problem(ypea.Real("x", 10, -5.12, 5.12), lambda s: B.rastrigin(s.x), vectorized=True,
                        name="rastrigin", optimum=0.0)


@figure
def convergence():
    problem = _rastrigin10()
    results = [alg.solve(problem, seed=1) for alg in (ypea.DE(max_nfe=20_000), ypea.PSO(max_nfe=20_000))]
    ax = ypea.plot.convergence(*results, error=True)
    ax.set_title("Rastrigin, 10 dimensions")
    ax.figure.set_size_inches(6, 3.6)
    save(ax.figure, "convergence.svg")


@figure
def convergence_many():
    problem = _rastrigin10()
    algs = [ypea.GA(max_nfe=20_000), ypea.PSO(max_nfe=20_000), ypea.DE(max_nfe=20_000),
            ypea.CMAES(max_nfe=20_000), ypea.LSHADE(max_nfe=20_000), ypea.TLBO(max_nfe=20_000)]
    results = [alg.solve(problem, seed=1) for alg in algs]
    ax = ypea.plot.convergence(*results, error=True)
    ax.set_title("Six algorithms on Rastrigin, 10 dimensions (seed 1)")
    ax.figure.set_size_inches(7.5, 4)
    _color_by_algorithm(ax)
    ax.get_legend().remove()
    _label_line_ends(ax)
    save(ax.figure, "convergence-many.svg")


# one color and line style per algorithm, the same in every figure that compares algorithms
ALGORITHM_STYLES = {
    "DE": ("C0", "-"), "PSO": ("C1", "-"), "CMA-ES": ("C2", "-"), "GA": ("C3", "--"),
    "L-SHADE": ("C4", "--"), "TLBO": ("C5", "-."),
}


def _color_by_algorithm(ax):
    for line in ax.get_lines():
        color, style = ALGORITHM_STYLES.get(line.get_label(), (None, None))
        if color:
            line.set_color(color)
            line.set_linestyle(style)


def _label_line_ends(ax):
    """Name each line at its right end, spreading labels that would overlap (log axis)."""
    ends = []
    for line in ax.get_lines():
        if line.get_label().startswith("_"):
            continue
        x, y = line.get_xdata(), line.get_ydata()
        ends.append([float(np.log10(y[-1])), float(x[-1]), line])
    ends.sort(key=lambda e: e[0])
    low, high = (np.log10(v) for v in ax.get_ylim())
    gap = 0.055 * (high - low)
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
    x_end = max(e[1] for e in ends)
    for y_label, x, line in ends:
        y = line.get_ydata()[-1]
        ax.annotate(line.get_label(), (x, y), (x_end * 1.03, 10 ** y_label), va="center", fontsize=9,
                    color=line.get_color(), annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": line.get_color(), "linewidth": 0.6})


def _small_report():
    problems = [B.problem("rastrigin", 10, shift=True), B.problem("rosenbrock", 10, shift=True)]
    algs = {"DE": ypea.DE(), "PSO": ypea.PSO(), "CMA-ES": ypea.CMAES()}
    exp = ypea.Experiment(algs, problems, runs=10, max_nfe=10_000, seed=1)
    return exp.run().report()


@figure
def experiment():
    rep = _small_report()
    p = rep.problems[0]
    fig = plt.figure(figsize=(9, 6.6))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 0.65], hspace=0.6, wspace=0.6)
    a, b = fig.add_subplot(grid[0, :2]), fig.add_subplot(grid[0, 2:])
    c = fig.add_subplot(grid[1, 1:3])
    rep.plot_convergence(p, ax=a)
    _color_by_algorithm(a)
    for band, line in zip(a.collections, [x for x in a.get_lines() if not x.get_label().startswith("_")],
                          strict=False):
        band.set_color(line.get_color())
    a.legend(fontsize=9)
    a.set_title("Median and middle 50% of 10 runs")
    rep.plot_box(p, ax=b)
    for line in b.get_lines():  # medians in a neutral color, so orange keeps meaning PSO
        if line.get_color() in ("C1", "#ff7f0e"):
            line.set_color(INK)
    b.set_title("Final error of each run")
    fig.text(0.5, 0.965, "Shifted Rastrigin, 10 dimensions, 10 runs", ha="center", fontsize=11, weight="bold")
    rep.plot_ranks(ax=c)
    for bar in c.patches:
        c.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, f"{bar.get_height():.1f}",
               ha="center", va="bottom", fontsize=9)
    c.set_ylim(0, 3.5)
    c.set_ylabel("Average rank")
    c.set_title("Average rank over Rastrigin and Rosenbrock\n(from the mean final error, 1 = best)")
    save(fig, "experiment.svg")


# ---------------------------------------------------------------- benchmarks and problems

@figure
def benchmarks():
    names = ["sphere", "rosenbrock", "rastrigin", "ackley", "griewank", "schwefel_2_26",
             "levy", "michalewicz", "styblinski_tang", "alpine1", "salomon", "expanded_schaffer_f6"]
    titles = {"schwefel_2_26": "Schwefel 2.26", "styblinski_tang": "Styblinski-Tang", "alpine1": "Alpine 1",
              "expanded_schaffer_f6": "Expanded Schaffer F6"}
    log_scale = ("sphere", "rosenbrock", "griewank")
    fig, axes = plt.subplots(4, 3, figsize=(9, 12.4))
    for ax, name in zip(axes.flat, names, strict=True):
        prob = B.problem(name, 2)
        var = prob.vars[0]
        lb, ub = float(np.min(var.lb)), float(np.max(var.ub))
        title = titles.get(name, name.capitalize())
        if name in ("rastrigin", "ackley", "griewank", "levy", "alpine1", "salomon", "expanded_schaffer_f6"):
            lb, ub = max(lb, -10.0), min(ub, 10.0)  # zoom in, so the many local minima show
        x_range, y_range = (lb, ub), (lb, ub)
        if name == "rosenbrock":  # zoom in on the curved valley and its minimum at (1, 1)
            x_range, y_range = (-2.0, 2.0), (-1.0, 3.0)
            title += ", zoomed"
        xx, yy = np.meshgrid(np.linspace(*x_range, 300), np.linspace(*y_range, 300))
        z = getattr(B, name)(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        if name in log_scale:
            z = np.log10(z - z.min() + 1e-3)
            title += " (log)"
        ax.contourf(xx, yy, z, levels=30, cmap="viridis")
        ax.set_title(title, fontsize=11)
        for axis, (lo, hi) in ((ax.xaxis, x_range), (ax.yaxis, y_range)):
            ticks = [lo, 0, hi] if lo < 0 < hi else [lo, hi]
            if name == "michalewicz":
                axis.set_ticks(ticks, ["0", "π"])
            else:
                axis.set_ticks(ticks, [f"{t:g}" for t in ticks])
        ax.tick_params(labelsize=9)
        ax.set_aspect("equal")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    key = fig.add_axes((0.3, 0.012, 0.4, 0.012))
    key.imshow(np.linspace(0, 1, 256)[None], cmap="viridis", aspect="auto")
    key.set_xticks([0, 255], ["lower", "higher"], fontsize=9)
    key.set_yticks([])
    key.set_title("Colors are scaled separately for each function", fontsize=9)
    save(fig, "benchmarks.png")


@figure
def tsp():
    problem = P.random_tsp(50, seed=2)
    result = ypea.GA(max_nfe=50_000, space="native").solve(problem, seed=1)
    random_tour = np.random.default_rng(0).permutation(50)
    random_length = float(problem.evaluate(problem.decode_one(problem.encode({"tour": random_tour})))[0])
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4))
    P.plot_tour(problem, random_tour, ax=a)
    a.set_title(f"Random tour, length {random_length:,.1f}")
    P.plot_tour(problem, result, ax=b)
    b.set_title(f"GA tour, length {result.best.obj_value:,.1f}")
    for ax in (a, b):
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for line in ax.lines:
            line.set_linewidth(1.0)
    save(fig, "tsp.svg")


@figure
def job_shop():
    """The ft10 schedule (seed 1) of the job shop application example."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import job_shop as example

    problem = example.make_problem("ft10")
    result = ypea.ILS(max_nfe=300_000).solve(problem, seed=1)
    save(example.plot_gantt(problem, result), "job-shop-ft10.svg")


@figure
def economic_dispatch():
    """The dispatch (seed 1) of both systems of the economic dispatch application example."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import economic_dispatch as example

    result_6 = ypea.LSHADE(max_nfe=30_000).solve(example.make_problem_6(), seed=1)
    result_13 = ypea.DE(max_nfe=100_000).solve(example.make_problem_13(), seed=1)
    save(example.plot_dispatch(result_6, result_13), "economic-dispatch.svg")


@figure
def pid_tuning():
    """Step responses of the PID tuning application example."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import pid_tuning as example

    result = ypea.LSHADE(max_nfe=3_000).solve(example.make_problem(), seed=1)
    save(example.plot_responses(result), "pid-tuning.svg")


@figure
def portfolio():
    """The front of the portfolio application example against the unconstrained frontier."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import portfolio as example

    result = ypea.NSGAII(max_nfe=100_000).solve(example.make_problem(), seed=1)
    save(example.plot_front(result), "portfolio.svg")


@figure
def supply_chain():
    """The front of the supply chain application example against the exact front."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import supply_chain as example

    result = ypea.NSGAIII(max_nfe=20_000, space="native").solve(example.make_problem(), seed=1)
    save(example.plot_front(result, example.exact_front()), "supply-chain.svg")


@figure
def system_identification():
    """Free-run validation of the system identification application example."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import system_identification as example

    result = ypea.GA(max_nfe=1_000, space="native").solve(example.make_problem(2), seed=1)
    save(example.plot_validation(result, 2), "system-identification.svg")


@figure
def vrptw():
    """The best routes of the VRPTW application example, C101 with 50 customers."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import vrptw as example

    problem = example.make_problem(50)
    result = ypea.MMAS(heuristic=example.closeness, max_nfe=50_000).solve(problem, seed=1)
    save(example.plot_routes(problem, result), "vrptw.svg")


@figure
def antenna_array():
    """The pattern and the layout of the best thinned array of the antenna array application example."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import antenna_array as example

    result = ypea.ILS(max_nfe=200_000).solve(example.make_problem(), seed=0)
    save(example.plot_pattern(result), "antenna-array.svg")


@figure
def water_network():
    """The best Hanoi design of the water network application example."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import water_network as example

    problem = example.make_problem("hanoi")
    result = ypea.DE(max_nfe=100_000).solve(problem, seed=1)
    save(example.plot_network(problem, result), "water-network.svg")


@figure
def graph_coloring():
    """The queen8_8 coloring with 9 colors of the graph coloring application example."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import graph_coloring as example

    problem = example.make_problem(8, 9)
    result = example.tabu_search(1_000_000).solve(problem, seed=6)
    save(example.plot_coloring(problem, result), "graph-coloring.svg")


@figure
def inventory():
    """Cost per day of each location in the inventory example: tuned separately and jointly by CMA-ES."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import inventory as example

    result = ypea.CMAES(pop_size=50, max_nfe=10_000).solve(example.make_problem(), seed=1)
    best = result.best.solution
    save(example.plot_costs(best.s, best.q, "CMA-ES"), "inventory.svg")


@figure
def tsp_tours():
    """The tours of MMAS on eil51 and st70, from the TSP application example."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import tsp as example

    problems = []
    results = []
    for name in ["eil51", "st70"]:
        problem = example.make_problem(name)
        result = ypea.MMAS(heuristic=example.closeness, max_nfe=100_000).solve(problem, seed=1)
        problems.append(problem)
        results.append(result)
    save(example.plot_tours(problems, results), "tsp-tours.svg")


@figure
def project_scheduling():
    """The resource use of the best schedule of the project scheduling application example."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "applications"))
    import project_scheduling as example

    problem = example.make_problem()
    start = example.sampled_orders(problem.info["project"], 100, seed=0)
    alg = ypea.GA(space="native", x0=start, max_nfe=20_000)
    result = alg.solve(problem, seed=3)
    save(example.plot_schedule(problem, result), "project-scheduling.svg")


# ---------------------------------------------------------------- constraints

@figure
def constraints():
    def objective(s):
        x, y = s.x[..., 0], s.x[..., 1]
        f = (x - 2) ** 2 + (y - 1) ** 2
        g = np.stack([x ** 2 - y, x + y - 2], axis=-1)  # x^2 <= y and x + y <= 2
        return f, g
    problem = ypea.Problem(ypea.Real("x", 2, -2, 3), objective, vectorized=True)
    seen = []
    result = ypea.DE(max_iter=40, pop_size=30).solve(
        problem, seed=1, callbacks=[lambda a: seen.append(a.problem.vars[0].decode(a.pop.X).copy())
                                    if a.iter in (1, 8) else None])
    g = np.linspace(-2, 3, 300)
    xx, yy = np.meshgrid(g, g)
    f = (xx - 2) ** 2 + (yy - 1) ** 2
    feasible = (xx ** 2 <= yy) & (xx + yy <= 2)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.contour(xx, yy, f, levels=15, colors="0.85", linewidths=0.6)
    ax.contourf(xx, yy, feasible, levels=[0.5, 1.5], colors=["#9ecae1"], alpha=0.6)
    edge = np.linspace(-2, 1, 200)
    ax.plot(edge, edge ** 2, color="#3182bd", linewidth=1.4)
    ax.plot([-2, 3], [4, -1], color="#3182bd", linewidth=1.4)
    ax.text(-1.55, 2.55, "y = x²", color="#3182bd", fontsize=10)
    ax.text(2.0, -0.35, "x + y = 2", color="#3182bd", fontsize=10)
    ax.scatter(*seen[0].T, s=16, facecolors="none", edgecolors="0.35", label="population at iteration 1")
    ax.scatter(*seen[-1].T, s=16, color="#d62728", label="population at iteration 8")
    best = result.best.solution.x
    ax.scatter(*best, marker="*", s=110, color="black", zorder=3)
    ax.annotate(f"best after 40 iterations\n({best[0]:.3f}, {best[1]:.3f})", best, (1.35, 2.2), fontsize=9,
                arrowprops={"arrowstyle": "->", "color": "0.3"})
    ax.scatter(2, 1, marker="x", s=50, color="0.3")
    ax.text(2.1, 1.1, "unconstrained\nminimum (2, 1)", fontsize=9, color="0.3")
    ax.set_xlim(-2, 3)
    ax.set_ylim(-2, 3)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("DE with the feasibility rules: feasible region in blue")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9, frameon=False)
    save(fig, "constraints.svg")


# ---------------------------------------------------------------- several objectives

@figure
def fronts():
    two = ["zdt1", "zdt2", "zdt3", "zdt4", "zdt6"]
    three = ["dtlz1", "dtlz2", "dtlz7"]
    fig = plt.figure(figsize=(10, 10.4))
    grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.25], hspace=0.45)
    fig.text(0.5, 0.95, "Two objectives (ZDT)", ha="center", fontsize=12, weight="bold")
    for i, name in enumerate(two):
        ax = fig.add_subplot(grid[i // 3, i % 3])
        front = B.pareto_front(name, 2000)
        ax.scatter(*front.T, s=2, color="C0", linewidths=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.85, 1.05) if name == "zdt3" else ax.set_ylim(0, 1.05)
        ax.set_xlabel("$f_1$")
        ax.set_ylabel("$f_2$")
        ax.grid(alpha=0.3)
        ax.set_title(name.upper())
    fig.text(0.5, 0.36, "Three objectives (DTLZ)", ha="center", fontsize=12, weight="bold")
    for i, name in enumerate(three):
        ax = fig.add_subplot(grid[2, i], projection="3d")
        front = B.pareto_front(name, 1500, m=3)
        ax.scatter(*front.T, s=1.5, color="C0", linewidths=0)
        ax.view_init(elev=25, azim=40)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 0))
        ax.set_xlabel("$f_1$")
        ax.set_ylabel("$f_2$")
        ax.set_zlabel("$f_3$")
        ax.tick_params(labelsize=7)
        ax.set_title(name.upper())
    save(fig, "pareto-fronts.png")


@figure
def front():
    problem = B.multi_problem("zdt1", front_points=500)
    result = ypea.NSGAII(max_nfe=20_000).solve(problem, seed=1)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(*result.front.obj_values.T, s=6, color="C0", alpha=0.6, linewidths=0, label="NSGA-II solutions",
               zorder=2)
    ax.plot(*problem.info["pareto_front"].T, color="black", linewidth=1.1, linestyle=(0, (4, 3)),
            label="true front", zorder=3)
    ax.set_xlabel("$f_1$")
    ax.set_ylabel("$f_2$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title("ZDT1")
    save(fig, "front.svg")


@figure
def indicators():
    rng = np.random.default_rng(4)
    f1 = np.sort(rng.random(8))
    pts = np.column_stack([f1, 1 - np.sqrt(f1) + 0.08 + 0.05 * rng.random(8)])
    true = B.pareto_front("zdt1", 200)
    ref = np.array([1.1, 1.1])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    # hypervolume: the union of the boxes between each point and the reference point
    order = np.argsort(pts[:, 0])
    p = pts[order]
    xs = np.r_[p[:, 0], ref[0]]
    for i in range(len(p)):
        a.add_patch(plt.Rectangle((xs[i], p[i, 1]), xs[i + 1] - xs[i], ref[1] - p[i, 1], color="#9ecae1"))
    a.scatter(*p.T, color="#d62728", zorder=3, label="front found")
    a.scatter(*ref, marker="s", color="black")
    a.annotate("reference (1.1, 1.1)", ref, (0.62, 1.2), fontsize=9, arrowprops={"arrowstyle": "->", "color": "0.3"})
    a.plot(*true.T, color="0.35", lw=1, label="true front")
    hv = ypea.indicators.hypervolume(pts, ref)
    a.set_title(f"Hypervolume (blue area) = {hv:.3f}")
    a.legend(fontsize=8, loc="lower left")
    # IGD: mean distance from each of the 200 true front points to the nearest point found
    sample = true[::20]
    d = np.linalg.norm(sample[:, None] - pts[None], axis=-1)
    near = pts[d.argmin(axis=1)]
    for s, n in zip(sample, near, strict=True):
        b.plot([s[0], n[0]], [s[1], n[1]], color="#e6550d", lw=0.9, ls=(0, (2, 1.5)))
    b.plot(*true.T, color="0.35", lw=1, label="true front (200 points)")
    b.scatter(*sample.T, s=12, color="0.3", label="10 of them, with their distances")
    b.scatter(*pts.T, color="#d62728", zorder=3, label="front found")
    b.set_title(f"IGD = {ypea.indicators.igd(pts, true):.3f}: the mean of all 200 distances")
    b.legend(fontsize=8, loc="upper right")
    for ax in (a, b):
        ax.set_xlabel("$f_1$")
        ax.set_ylabel("$f_2$")
        ax.set_xlim(-0.05, 1.25)
        ax.set_ylim(-0.05, 1.3)
        ax.set_aspect("equal")
    save(fig, "indicators.svg")


# ---------------------------------------------------------------- operators

@figure
def operators():
    from ypea.operators import SBX, PolynomialMutation
    rng = np.random.default_rng(1)
    n = 20_000
    x1, x2 = np.full((n, 1), 0.3), np.full((n, 1), 0.7)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for eta, style in ((2, "--"), (15, "-")):
        child = np.concatenate(SBX(eta=eta, prob=1.0, prob_var=1.0)(x1, x2, rng))
        a.hist(child[:, 0], bins=120, range=(0, 1), histtype="step", density=True, ls=style, label=f"eta = {eta}")
    for parent in (0.3, 0.7):
        a.annotate("parent", (parent, 0), (parent, -0.2), xycoords=("data", "axes fraction"),
                   textcoords=("data", "axes fraction"), ha="center", va="top", fontsize=8, color="0.3",
                   arrowprops={"arrowstyle": "->", "color": "0.4"})
    a.set_title(f"SBX: {2 * n:,} children of the parents 0.3 and 0.7")
    a.set_xlabel("Child code", labelpad=14)
    a.legend()
    x = np.full((n, 1), 0.3)
    for eta, style in ((5, "--"), (20, "-")):
        child = PolynomialMutation(prob=1.0, eta=eta)(x, rng)
        b.hist(child[:, 0], bins=120, range=(0, 1), histtype="step", density=True, ls=style, label=f"eta = {eta}")
    b.annotate("start", (0.3, 0), (0.3, -0.2), xycoords=("data", "axes fraction"),
               textcoords=("data", "axes fraction"), ha="center", va="top", fontsize=8, color="0.3",
               arrowprops={"arrowstyle": "->", "color": "0.4"})
    b.set_title(f"Polynomial mutation: {n:,} mutations of 0.3")
    b.set_xlabel("Mutated code", labelpad=14)
    b.legend()
    a.set_ylabel("Probability density")
    save(fig, "operators.svg")


# ---------------------------------------------------------------- one figure per algorithm

SNAPSHOTS = (1, 5, 20, 50)


SNAPSHOT_MARKERS = ("o", "s", "^", "D")


CLOSE_UP = ("bbo", "nelder-mead")  # late maps zoom in, because the points shrink to a speck


def _search_snapshots(make, name):
    """Four maps of the current solutions on 2-D Rastrigin and the best error, with matching markers."""
    var = ypea.Real("x", 2, -5.12, 5.12)
    problem = ypea.Problem(var, lambda s: B.rastrigin(s.x), vectorized=True, name="rastrigin", optimum=0.0)
    seen = {}

    def keep(alg):
        if alg.iter in SNAPSHOTS:
            rulers = alg.imperialists.copy() if name == "ica" else None
            seen[alg.iter] = (var.decode(alg.pop.X).copy(), var.decode(alg.best.X)[0].copy(), alg.nfe, rulers)
    solver = make(max_iter=SNAPSHOTS[-1])
    result = solver.solve(problem, seed=1, callbacks=[keep])
    g = np.linspace(-5.12, 5.12, 250)
    xx, yy = np.meshgrid(g, g)
    z = B.rastrigin(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    fig = plt.figure(figsize=(8.4, 4.6))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.6], wspace=0.5)
    axes = [fig.add_subplot(grid[i // 2, i % 2]) for i in range(4)] + [fig.add_subplot(grid[:, 2])]
    curve = axes[-1]
    ypea.plot.convergence(result, ax=curve, error=True)
    if curve.get_legend():
        curve.get_legend().remove()
    nfe, err = result.history.trace_nfe, result.history.trace_obj_value
    for ax, it, marker in zip(axes, SNAPSHOTS, SNAPSHOT_MARKERS, strict=False):
        ax.contourf(xx, yy, z, levels=12, cmap="Blues_r", alpha=0.2)
        ax.add_patch(plt.Rectangle((-5.12, -5.12), 10.24, 10.24, fill=False, edgecolor="0.6", linewidth=0.8))
        x_limits = y_limits = (-5.6, 5.6)
        close_up = None
        if it in seen:
            points, best, at, rulers = seen[it]
            if name in CLOSE_UP and it >= 20:  # a square around the best point that holds every point
                close_up = max(np.abs(points - best).max() * 1.4, 1e-6)
                x_limits = (best[0] - close_up, best[0] + close_up)
                y_limits = (best[1] - close_up, best[1] + close_up)
            if name == "nelder-mead":  # the simplex itself
                ax.add_patch(plt.Polygon(points, closed=True, fill=False, edgecolor="#d62728", linewidth=1))
            ax.scatter(*points.T, s=14, color="#d62728", edgecolors="white", linewidths=0.4, zorder=2)
            if close_up is not None:  # how many points sit at the same place
                places, counts = np.unique(points, axis=0, return_counts=True)
                for place, count in zip(places, counts, strict=True):
                    if count > 1:
                        ax.annotate(f"{count}", place, xytext=(5, 4), textcoords="offset points", fontsize=7)
            if rulers is not None:
                ax.scatter(*points[rulers].T, marker="*", s=70, color="#d62728", edgecolors="black",
                           linewidths=0.6, zorder=3, label="imperialist")
                ax.legend(loc="lower left", fontsize=7, handletextpad=0.2, borderpad=0.3)
            ax.scatter(*best, marker="D", s=34, facecolors="none", edgecolors="black", linewidths=1, zorder=3)
            title = f"{marker_name(marker)} iteration {it}, {len(points)} points"
            if close_up is not None:
                title += f"\nclose-up, width {2 * close_up:.2g}"
            ax.set_title(title, fontsize=9)
            k = np.searchsorted(nfe, at, side="right") - 1
            curve.plot(at, err[k], marker, color="black", markersize=6, markerfacecolor="white", zorder=3)
        ax.scatter(0, 0, marker="+", color="black", s=40, linewidths=0.8, zorder=1)
        ax.set_xlim(*x_limits)
        ax.set_ylim(*y_limits)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    curve.set_title(f"Best error so far: {err[-1]:.2g} after {result.nfe:,} evaluations", fontsize=9)
    for at, size, _reason in getattr(solver, "restart_log", []):
        curve.axvline(at, color="0.5", linestyle=":", linewidth=1)
        curve.annotate(f"restart, {size} samples", (at, 0.97), xycoords=("data", "axes fraction"), rotation=90,
                       ha="right", va="top", fontsize=8, color="0.35")
    if name == "ipop-cmaes" and not solver.restart_log:
        curve.text(0.97, 0.97, "no restart in 50 iterations", transform=curve.transAxes, ha="right", va="top",
                   fontsize=8, color="0.35")
    curve.set_ylabel("Best objective error")
    save(fig, f"algorithm-{name}.png")


def marker_name(marker):
    """The marker as a text symbol, for the map titles."""
    return {"o": "○", "s": "□", "^": "△", "D": "◇"}[marker]


def _front_snapshot(make, name):
    problem = B.multi_problem("zdt1", dim=10, front_points=500)
    result = make(max_nfe=10_000).solve(problem, seed=1)
    true = problem.info["pareto_front"]
    fig, ax = plt.subplots(figsize=(5, 3.8))
    found = result.front.obj_values
    ax.scatter(*found.T, s=6, color="C0", alpha=0.6, linewidths=0, label=f"{len(found)} returned solutions", zorder=2)
    ax.plot(*true.T, color="black", linewidth=1.1, linestyle=(0, (4, 3)), label="true front", zorder=3)
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-0.05, max(1.1, float(found[:, 1].max()) + 0.05))
    ax.set_xlabel("$f_1$")
    ax.set_ylabel("$f_2$")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title(f"{result.algorithm} on ZDT1, 10 variables, {result.nfe:,} evaluations", fontsize=10)
    save(fig, f"algorithm-{name}.png")


ALGORITHMS = {
    "abc": ypea.ABC, "acor": ypea.ACOR, "ba": ypea.BA, "bbo": ypea.BBO, "ca": ypea.CA, "cmaes": ypea.CMAES,
    "de": ypea.DE, "fa": ypea.FA, "ga": ypea.GA, "hs": ypea.HS, "ica": ypea.ICA, "ipop-cmaes": ypea.IPOPCMAES,
    "iwo": ypea.IWO, "jade": ypea.JADE, "lshade": ypea.LSHADE, "nelder-mead": ypea.NelderMead,
    "pso": ypea.PSO, "random-search": ypea.RandomSearch, "sa": ypea.SA, "shade": ypea.SHADE, "tlbo": ypea.TLBO,
}
MULTI = {"nsga2": ypea.NSGAII, "nsga3": ypea.NSGAIII, "moead": ypea.MOEAD, "mopso": ypea.MOPSO, "spea2": ypea.SPEA2}


@figure
def algorithms():
    for name, cls in ALGORITHMS.items():
        _search_snapshots(cls, name)
    for name, cls in MULTI.items():
        _front_snapshot(cls, name)


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(FIGURES)
    for key in wanted:
        if key.startswith("algorithm-"):
            name = key.removeprefix("algorithm-")
            (_search_snapshots if name in ALGORITHMS else _front_snapshot)({**ALGORITHMS, **MULTI}[name], name)
        else:
            FIGURES[key]()
