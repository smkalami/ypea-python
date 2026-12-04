"""Neighborhoods: the local moves of each variable type, for the local search methods.

A neighborhood lists the moves of one solution (``moves``), draws random ones (``sample``),
builds the neighbors (``apply``) and gives each move its tabu attributes (``attributes``).
Each variable type has one class with these move kinds:

| Type | Kinds (the first is the basic move) | A made move makes tabu |
|---|---|---|
| Permutation | swap, insertion, inversion | an item going back to where it was (inversion: a removed edge returning) |
| Integer | step (plus or minus 1), reset (another value) | the component going back to its old value |
| Binary | flip | flipping that bit again |
| Real | coordinate (one component plus or minus ``step``), gaussian (noise on all) | the component moving back |
| Selection | replace (an item with an unused one), swap (two positions) | the removed item coming back |
| BinarySelection | swap (a one and a zero) | the removed item coming back |
| Partition, BinaryPartition | move (an item to another group), swap (items of two groups) | the item going back |
| FixedSum | transfer (part of one element to another with the same sum) | the reverse transfer |

``ProblemNeighborhood`` joins the neighborhoods of all variables of a problem and works on
code vectors: a random move picks a variable, then a kind, uniformly at random. Its moves
are tuples (variable index, kind, move), where a move is a float array: the row of a
variable with ``count`` (0 otherwise), then the move's own columns. All random numbers
come from the methods that ``ypea.StudioRng`` offers.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .variables import (
    Binary,
    BinaryPartition,
    BinarySelection,
    FixedSum,
    Integer,
    Partition,
    Permutation,
    Real,
    Selection,
)

__all__ = [
    "BinarySelectionNeighborhood", "FixedSumNeighborhood", "IntegerNeighborhood", "Neighborhood",
    "PartitionNeighborhood", "PermutationNeighborhood", "ProblemNeighborhood", "RealNeighborhood",
    "SelectionNeighborhood", "neighborhood",
]

INF = np.inf


def _pairs(n):
    i, j = np.triu_indices(n, 1)
    return np.column_stack([i, j]).astype(float)


def _two(rng, n, size):
    """``size`` random pairs of distinct positions in 0..n-1, as (i, j) with i < j."""
    i = rng.integers(n, size=size)
    j = (i + 1 + rng.integers(n - 1, size=size)) % n
    return np.column_stack([np.minimum(i, j), np.maximum(i, j)]).astype(float)


def _pad(a, q):
    a = np.asarray(a, dtype=np.int64).reshape(len(a), -1)
    return a if a.shape[1] == q else np.hstack([a, np.full((len(a), q - a.shape[1]), -1, np.int64)])


class Neighborhood:
    """Moves of one variable. Subclasses work on one row (a flat array or a partition) and
    set ``kinds``, ``row_attributes_size`` (the size of a row's attribute space) and ``row_size``
    (its number of elements)."""

    kinds: tuple = ()

    def __init__(self, var, kinds=None):
        self.var = var
        self.kinds = tuple(self.kinds if kinds is None else kinds)
        bad = set(self.kinds) - set(type(self).kinds)
        if bad or not self.kinds:
            raise ValueError(f"{var.name}: unknown move kinds {sorted(bad)}, choose from {type(self).kinds}")
        self.rows = getattr(var, "rows", 1)

    # one row: subclasses implement these

    def row_count(self, row, kind):
        raise NotImplementedError

    def row_moves(self, row, kind):
        raise NotImplementedError

    def row_sample(self, row, kind, size, rng):
        raise NotImplementedError

    def row_apply(self, row, kind, moves):
        raise NotImplementedError

    def row_attributes(self, row, kind, moves):
        """(made, checked): the attributes a move makes tabu, and those that make it tabu."""
        raise NotImplementedError

    def row_touched(self, row, kind, moves):
        """The elements a move changes (positions, components or items), or None for all."""
        raise NotImplementedError

    # the whole variable

    def split(self, x):
        if isinstance(self.var, (Integer, Real, FixedSum)):
            return [np.asarray(x).reshape(-1)]
        return [x] if getattr(self.var, "count", None) is None else list(x)

    def join(self, rows):
        if isinstance(self.var, (Integer, Real, FixedSum)):
            return rows[0].reshape(self.var.shape)
        if getattr(self.var, "count", None) is None:
            return rows[0]
        return np.array(rows) if self.var.array_valued else list(rows)

    def count(self, x, kind):
        return sum(self.row_count(row, kind) for row in self.split(x))

    def sample_count(self, x, kind):
        """How many random moves a pass draws when the neighborhood is unlimited."""
        return self.count(x, kind)

    def moves(self, x, kind):
        out = [np.column_stack([np.full(len(m), r), m]) for r, row in enumerate(self.split(x))
               if len(m := self.row_moves(row, kind))]
        return np.concatenate(out) if out else np.zeros((0, 2))

    def sample(self, x, kind, size, rng):
        rows = self.split(x)
        ok = [r for r, row in enumerate(rows) if self.row_count(row, kind)]
        if not ok or not size:
            return np.zeros((0, 2))
        which = np.full(size, ok[0]) if len(ok) == 1 else np.asarray(ok)[rng.integers(len(ok), size=size)]
        out = [np.column_stack([np.full(n, r), self.row_sample(rows[r], kind, n, rng)])
               for r in ok if (n := int(np.sum(which == r)))]
        return np.concatenate(out)

    def _by_row(self, moves):
        r = moves[:, 0].astype(int)
        return [(k, np.flatnonzero(r == k)) for k in np.unique(r)]

    def apply(self, x, kind, moves):
        """The neighbors, one per move, as a list of values."""
        rows = self.split(x)
        out = [None] * len(moves)
        for r, idx in self._by_row(moves):
            for i, y in zip(idx, self.row_apply(rows[r], kind, moves[idx, 1:]), strict=True):
                new = list(rows)
                new[r] = y
                out[i] = self.join(new)
        return out

    def attributes(self, x, kind, moves):
        rows = self.split(x)
        made, checked = np.full((len(moves), 2), -1, np.int64), np.full((len(moves), 2), -1, np.int64)
        for r, idx in self._by_row(moves):
            m, c = self.row_attributes(rows[r], kind, moves[idx, 1:])
            made[idx] = np.where(_pad(m, 2) >= 0, _pad(m, 2) + r * self.row_attributes_size, -1)
            checked[idx] = np.where(_pad(c, 2) >= 0, _pad(c, 2) + r * self.row_attributes_size, -1)
        return made, checked

    def touched(self, x, kind, moves):
        rows = self.split(x)
        out = np.full((len(moves), 2), -1, np.int64)
        for r, idx in self._by_row(moves):
            t = self.row_touched(rows[r], kind, moves[idx, 1:])
            if t is None:
                return None
            out[idx] = _pad(t, 2) + r * self.row_size
        return out


class PermutationNeighborhood(Neighborhood):
    """Swap two positions, move one item to another position (insertion), or reverse the
    segment between two positions (inversion, 2-opt on a tour)."""

    kinds = ("swap", "insertion", "inversion")

    def __init__(self, var, kinds=None, inversion_attribute="edges"):
        super().__init__(var, kinds)
        n = self.row_size = var.n
        self.row_attributes_size = 2 * n * n
        if inversion_attribute not in ("edges", "positions"):
            raise ValueError("inversion_attribute must be 'edges' or 'positions'")
        self.inversion_attribute = inversion_attribute

    def row_count(self, row, kind):
        n = len(row)
        return 0 if n < 2 else (n - 1) ** 2 if kind == "insertion" else n * (n - 1) // 2

    def row_moves(self, row, kind):
        n = len(row)
        if kind != "insertion":
            return _pairs(n)
        i, j = np.nonzero(~np.eye(n, dtype=bool))
        keep = j != i - 1  # moving item i - 1 to i is the same as moving item i to i - 1
        return np.column_stack([i[keep], j[keep]]).astype(float)

    def row_sample(self, row, kind, size, rng):
        if kind != "insertion":
            return _two(rng, len(row), size)
        n = len(row)
        i = rng.integers(n, size=size)
        return np.column_stack([i, (i + 1 + rng.integers(n - 1, size=size)) % n]).astype(float)

    def row_apply(self, row, kind, moves):
        i, j = moves[:, 0].astype(int)[:, None], moves[:, 1].astype(int)[:, None]
        p = np.arange(len(row))[None, :]
        if kind == "swap":
            src = np.where(p == i, j, np.where(p == j, i, p))
        elif kind == "inversion":
            src = np.where((p >= i) & (p <= j), i + j - p, p)
        else:  # item at i goes to position j
            fwd = np.where((p >= i) & (p < j), p + 1, p)
            back = np.where((p > j) & (p <= i), p - 1, p)
            src = np.where(p == j, i, np.where(i < j, fwd, back))
        return row[src]

    def row_attributes(self, row, kind, moves):
        n = len(row)
        i, j = moves[:, 0].astype(int), moves[:, 1].astype(int)
        a, b = row[i], row[j]
        if kind == "insertion":
            # moving to the next position is also a swap with the neighbor, so both items count
            adj = np.abs(i - j) == 1
            return (np.column_stack([a * n + i, np.where(adj, b * n + j, -1)]),
                    np.column_stack([a * n + j, np.where(adj, b * n + i, -1)]))
        if kind == "inversion" and self.inversion_attribute == "edges":
            def edge(u, v):
                return n * n + np.minimum(u, v) * n + np.maximum(u, v)
            before, after = row[(i - 1) % n], row[(j + 1) % n]
            return (np.column_stack([edge(before, a), edge(b, after)]),
                    np.column_stack([edge(before, b), edge(a, after)]))
        return np.column_stack([a * n + i, b * n + j]), np.column_stack([a * n + j, b * n + i])

    def row_touched(self, row, kind, moves):
        return moves[:, :2].astype(int)


class IntegerNeighborhood(Neighborhood):
    """Change one component by plus or minus 1 (step), or set it to another value (reset).
    Binary variables have one kind, flip."""

    kinds = ("step", "reset")

    def __init__(self, var, kinds=None):
        if isinstance(var, Binary):
            kinds = ("reset",) if kinds in (None, ("flip",), ["flip"]) else kinds
        super().__init__(var, kinds)
        self.lb, self.ub = var.lb.reshape(-1), var.ub.reshape(-1)
        self.width = self.ub - self.lb + 1
        self.row_size = len(self.lb)
        self.row_attributes_size = self.row_size * int(self.width.max())

    def row_count(self, row, kind):
        if kind == "reset":
            return int(np.sum(self.width - 1))
        return int(np.sum(row > self.lb) + np.sum(row < self.ub))

    def row_moves(self, row, kind):
        if kind == "reset":
            c = np.repeat(np.arange(len(row)), self.width - 1)
            start = np.repeat(np.cumsum(self.width - 1) - (self.width - 1), self.width - 1)
            k = np.arange(len(c)) - start  # 0 .. width - 2 inside each component
            v = self.lb[c] + (row[c] - self.lb[c] + 1 + k) % self.width[c]
            return np.column_stack([c, v]).astype(float)
        c = np.concatenate([np.flatnonzero(row > self.lb), np.flatnonzero(row < self.ub)])
        s = np.concatenate([-np.ones(np.sum(row > self.lb)), np.ones(np.sum(row < self.ub))])
        return np.column_stack([c, row[c] + s]).astype(float)

    def row_sample(self, row, kind, size, rng):
        free = np.flatnonzero(self.width > 1)
        c = free[rng.integers(len(free), size=size)]
        if kind == "reset":
            v = self.lb[c] + (row[c] - self.lb[c] + 1 + rng.integers(self.width[c] - 1, size=size)) % self.width[c]
        else:
            s = np.where(rng.random(size) < 0.5, -1, 1)
            s = np.where(row[c] + s > self.ub[c], -1, np.where(row[c] + s < self.lb[c], 1, s))
            v = row[c] + s
        return np.column_stack([c, v]).astype(float)

    def row_apply(self, row, kind, moves):
        c, v = moves[:, 0].astype(int), moves[:, 1].astype(np.int64)
        y = np.tile(row, (len(moves), 1))
        y[np.arange(len(moves)), c] = v
        return y

    def row_attributes(self, row, kind, moves):
        c, v = moves[:, 0].astype(int), moves[:, 1].astype(np.int64)
        w = int(self.width.max())
        return c * w + row[c] - self.lb[c], c * w + v - self.lb[c]

    def row_touched(self, row, kind, moves):
        return moves[:, :1].astype(int)


class RealNeighborhood(Neighborhood):
    """Move one component by plus or minus ``step`` times its range (coordinate), or add
    Gaussian noise with standard deviation ``step`` times the range to every component."""

    kinds = ("coordinate", "gaussian")

    def __init__(self, var, kinds=None, step=0.1):
        super().__init__(var, kinds)
        self.lb, self.ub = var.lb.reshape(-1), var.ub.reshape(-1)
        self.step = step
        self.row_size = len(self.lb)
        self.row_attributes_size = 2 * self.row_size

    def row_count(self, row, kind):
        if kind == "gaussian":
            return INF
        return int(np.sum((row > self.lb) & (self.step > 0)) + np.sum((row < self.ub) & (self.step > 0)))

    def row_moves(self, row, kind):
        c = np.concatenate([np.flatnonzero(row > self.lb), np.flatnonzero(row < self.ub)])
        s = np.concatenate([-np.ones(np.sum(row > self.lb)), np.ones(np.sum(row < self.ub))])
        return np.column_stack([c, s])

    def sample_count(self, x, kind):
        return 2 * self.row_size  # as many as the coordinate moves

    def row_sample(self, row, kind, size, rng):
        if kind == "gaussian":
            return rng.standard_normal((size, len(row)))
        c = rng.integers(len(row), size=size)
        s = np.where(rng.random(size) < 0.5, -1.0, 1.0)
        s = np.where(row[c] >= self.ub[c], -1.0, np.where(row[c] <= self.lb[c], 1.0, s))
        return np.column_stack([c, s])

    def row_apply(self, row, kind, moves):
        span = self.ub - self.lb
        if kind == "gaussian":
            return np.clip(row + self.step * span * moves, self.lb, self.ub)
        c = moves[:, 0].astype(int)
        y = np.tile(row, (len(moves), 1))
        k = np.arange(len(moves))
        y[k, c] = np.clip(row[c] + moves[:, 1] * self.step * span[c], self.lb[c], self.ub[c])
        return y

    def row_attributes(self, row, kind, moves):
        if kind == "gaussian":
            return np.full(len(moves), -1), np.full(len(moves), -1)
        c, up = moves[:, 0].astype(int), moves[:, 1] > 0
        return 2 * c + ~up, 2 * c + up

    def row_touched(self, row, kind, moves):
        return None if kind == "gaussian" else moves[:, :1].astype(int)


class SelectionNeighborhood(Neighborhood):
    """Replace a selected item with an unused one, or swap two positions."""

    kinds = ("replace", "swap")

    def __init__(self, var, kinds=None):
        super().__init__(var, kinds)
        self.row_size = var.k
        self.row_attributes_size = var.n + var.n * var.k

    def row_count(self, row, kind):
        n, k = self.var.n, self.var.k
        return k * (n - k) if kind == "replace" else k * (k - 1) // 2

    def row_moves(self, row, kind):
        if kind == "swap":
            return _pairs(len(row))
        unused = np.setdiff1d(np.arange(self.var.n), row)
        p, u = np.meshgrid(np.arange(len(row)), unused, indexing="ij")
        return np.column_stack([p.ravel(), u.ravel()]).astype(float)

    def row_sample(self, row, kind, size, rng):
        if kind == "swap":
            return _two(rng, len(row), size)
        unused = np.setdiff1d(np.arange(self.var.n), row)
        return np.column_stack([rng.integers(len(row), size=size),
                                unused[rng.integers(len(unused), size=size)]]).astype(float)

    def row_apply(self, row, kind, moves):
        a, b = moves[:, 0].astype(int), moves[:, 1].astype(int)
        y = np.tile(row, (len(moves), 1))
        k = np.arange(len(moves))
        if kind == "swap":
            y[k, a], y[k, b] = row[b], row[a]
        else:
            y[k, a] = b
        return y

    def row_attributes(self, row, kind, moves):
        a, b = moves[:, 0].astype(int), moves[:, 1].astype(int)
        if kind == "replace":
            return row[a], b
        n, k = self.var.n, self.var.k
        x, y = row[a], row[b]
        return (np.column_stack([n + x * k + a, n + y * k + b]), np.column_stack([n + x * k + b, n + y * k + a]))

    def row_touched(self, row, kind, moves):
        return moves[:, :1 if kind == "replace" else 2].astype(int)


class BinarySelectionNeighborhood(Neighborhood):
    """Swap a one and a zero."""

    kinds = ("swap",)

    def __init__(self, var, kinds=None):
        super().__init__(var, kinds)
        self.row_size = self.row_attributes_size = var.n

    def row_count(self, row, kind):
        return self.var.k * (self.var.n - self.var.k)

    def row_moves(self, row, kind):
        i, j = np.meshgrid(np.flatnonzero(row), np.flatnonzero(row == 0), indexing="ij")
        return np.column_stack([i.ravel(), j.ravel()]).astype(float)

    def row_sample(self, row, kind, size, rng):
        ones, zeros = np.flatnonzero(row), np.flatnonzero(row == 0)
        return np.column_stack([ones[rng.integers(len(ones), size=size)],
                                zeros[rng.integers(len(zeros), size=size)]]).astype(float)

    def row_apply(self, row, kind, moves):
        y = np.tile(row, (len(moves), 1))
        k = np.arange(len(moves))
        y[k, moves[:, 0].astype(int)] = 0
        y[k, moves[:, 1].astype(int)] = 1
        return y

    def row_attributes(self, row, kind, moves):
        return moves[:, 0].astype(int), moves[:, 1].astype(int)

    def row_touched(self, row, kind, moves):
        return moves[:, :2].astype(int)


class PartitionNeighborhood(Neighborhood):
    """Move an item to another group, or swap two items of different groups. Items keep
    their order inside each group, and a moved item goes to the end of its new group."""

    kinds = ("move", "swap")

    def __init__(self, var, kinds=None):
        super().__init__(var, kinds)
        self.row_size = var.n
        self.row_attributes_size = var.n * var.k
        self.matrix = isinstance(var, BinaryPartition)

    def _labels(self, row):
        if self.matrix:
            return np.argmax(row, axis=0)
        labels = np.empty(self.var.n, int)
        for g, items in enumerate(row):
            labels[np.asarray(items, int)] = g
        return labels

    def row_count(self, row, kind):
        n, k = self.var.n, self.var.k
        if kind == "move":
            return n * (k - 1)
        sizes = np.bincount(self._labels(row), minlength=k)
        return int((n * n - np.sum(sizes**2)) // 2)

    def row_moves(self, row, kind):
        lab = self._labels(row)
        if kind == "swap":
            p = _pairs(self.var.n).astype(int)
            return p[lab[p[:, 0]] != lab[p[:, 1]]].astype(float)
        i = np.repeat(np.arange(self.var.n), self.var.k - 1)
        g = (lab[i] + 1 + np.tile(np.arange(self.var.k - 1), self.var.n)) % self.var.k
        return np.column_stack([i, g]).astype(float)

    def row_sample(self, row, kind, size, rng):
        lab, n, k = self._labels(row), self.var.n, self.var.k
        if kind == "move":
            i = rng.integers(n, size=size)
            return np.column_stack([i, (lab[i] + 1 + rng.integers(k - 1, size=size)) % k]).astype(float)
        sizes = np.bincount(lab, minlength=k)
        # pick i among the items that have a partner, weighted by their number of partners
        partners = n - sizes[lab]
        cdf = np.cumsum(partners)
        i = np.minimum(np.searchsorted(cdf, rng.random(size) * cdf[-1], side="right"), n - 1)
        order = np.argsort(lab, kind="stable")
        start = np.concatenate([[0], np.cumsum(sizes)])
        # j is drawn among the items of the other groups: skip over the group of i
        u = rng.integers(partners[i], size=size)
        u = np.where(u >= start[lab[i]], u + sizes[lab[i]], u)
        j = order[u]
        return np.column_stack([np.minimum(i, j), np.maximum(i, j)]).astype(float)

    def _groups(self, row):
        return [list(np.flatnonzero(r)) for r in row] if self.matrix else [list(map(int, g)) for g in row]

    def _value(self, groups):
        if self.matrix:
            m = np.zeros((self.var.k, self.var.n), np.int64)
            for g, items in enumerate(groups):
                m[g, items] = 1
            return m
        return [np.array(items, dtype=np.int64) for items in groups]

    def row_apply(self, row, kind, moves):
        lab, base = self._labels(row), self._groups(row)
        out = []
        for a, b in moves[:, :2].astype(int):
            groups = [list(g) for g in base]
            if kind == "move":
                groups[lab[a]].remove(a)
                groups[b].append(a)
            else:
                ga, gb = groups[lab[a]], groups[lab[b]]
                ga[ga.index(a)], gb[gb.index(b)] = b, a
            out.append(self._value(groups))
        return out

    def row_attributes(self, row, kind, moves):
        lab, k = self._labels(row), self.var.k
        a, b = moves[:, 0].astype(int), moves[:, 1].astype(int)
        if kind == "move":
            return a * k + lab[a], a * k + b
        return (np.column_stack([a * k + lab[a], b * k + lab[b]]), np.column_stack([a * k + lab[b], b * k + lab[a]]))

    def row_touched(self, row, kind, moves):
        return moves[:, :1 if kind == "move" else 2].astype(int)


class FixedSumNeighborhood(Neighborhood):
    """Move a random part of one element to another element with the same fixed sum."""

    kinds = ("transfer",)

    def __init__(self, var, kinds=None):
        super().__init__(var, kinds)
        size = self.row_size = var.code_size
        self.row_attributes_size = size * size
        # elements that share a sum: all of them, or one row (axis=1) or column (axis=0)
        self.group = (np.zeros(size, int) if var.axis is None
                      else np.indices(var.shape)[1 - var.axis].reshape(-1))
        self.order = np.argsort(self.group, kind="stable")
        self.where = np.argsort(self.order)  # position of each element in ``order``

    def row_count(self, row, kind):
        sizes = np.bincount(self.group)
        return INF if np.any((sizes > 1)[self.group] & (row > 0)) else 0

    def sample_count(self, x, kind):
        sizes = np.bincount(self.group)
        return int(np.sum(sizes * (sizes - 1)))  # one per ordered pair of elements with the same sum

    def row_sample(self, row, kind, size, rng):
        sizes = np.bincount(self.group)
        src = np.flatnonzero((sizes > 1)[self.group] & (row > 0))
        a = src[rng.integers(len(src), size=size)]
        start = np.concatenate([[0], np.cumsum(sizes)])[self.group[a]]
        u = start + rng.integers(sizes[self.group[a]] - 1, size=size)
        b = self.order[np.where(u >= self.where[a], u + 1, u)]  # another element of the same group
        return np.column_stack([a, b, rng.random(size)])

    def row_apply(self, row, kind, moves):
        a, b = moves[:, 0].astype(int), moves[:, 1].astype(int)
        y = np.tile(row, (len(moves), 1))
        k = np.arange(len(moves))
        amount = moves[:, 2] * row[a]
        y[k, a] -= amount
        y[k, b] += amount
        return y

    def row_attributes(self, row, kind, moves):
        a, b = moves[:, 0].astype(int), moves[:, 1].astype(int)
        n = self.row_size
        return b * n + a, a * n + b

    def row_touched(self, row, kind, moves):
        return moves[:, :2].astype(int)


def neighborhood(var, kinds=None, *, step=0.1, inversion_attribute="edges"):
    """The neighborhood of a variable, with the given move kinds (default: all of them)."""
    if isinstance(var, Permutation):
        return PermutationNeighborhood(var, kinds, inversion_attribute)
    if isinstance(var, Integer):
        return IntegerNeighborhood(var, kinds)
    if isinstance(var, Real):
        return RealNeighborhood(var, kinds, step)
    if isinstance(var, Selection):
        return SelectionNeighborhood(var, kinds)
    if isinstance(var, BinarySelection):
        return BinarySelectionNeighborhood(var, kinds)
    if isinstance(var, Partition):
        return PartitionNeighborhood(var, kinds)
    if isinstance(var, FixedSum):
        return FixedSumNeighborhood(var, kinds)
    raise TypeError(f"{var.name}: no neighborhood for {type(var).__name__}")


class ProblemNeighborhood:
    """The moves of all variables of a problem, on code vectors.

    ``kinds`` maps a variable type or name to its move kinds (default: all kinds, and
    ``real_moves`` for Real variables). ``step`` is the Real step as a fraction of the range.
    """

    def __init__(self, problem, kinds=None, *, real_moves="coordinate", step=0.1, inversion_attribute="edges"):
        kinds = dict(kinds or {})
        self.problem = problem
        self.slices = list(pairwise(np.cumsum([0, *(v.code_size for v in problem.vars)])))
        self.parts = []
        for v in problem.vars:
            k = kinds.get(v.name, kinds.get(type(v)))
            if k is None and isinstance(v, Real):
                k = (real_moves,)
            self.parts.append(neighborhood(v, k, step=step, inversion_attribute=inversion_attribute))
        self.n_vars = len(self.parts)

    @property
    def step(self):
        return next((p.step for p in self.parts if isinstance(p, RealNeighborhood)), None)

    @step.setter
    def step(self, value):
        for p in self.parts:
            if isinstance(p, RealNeighborhood):
                p.step = value

    @property
    def has_real(self):
        return any(isinstance(p, RealNeighborhood) for p in self.parts)

    def values(self, code):
        """The decoded value of each variable."""
        X = np.asarray(code, dtype=float).reshape(1, -1)
        return [v.decode(X[:, a:b])[0] for v, (a, b) in zip(self.problem.vars, self.slices, strict=True)]

    def _kinds(self, level):
        """(variable, kind) pairs of a level: all kinds, or the level-th kind of each variable (VND)."""
        if level is None:
            return [(v, k) for v, p in enumerate(self.parts) for k in p.kinds]
        return [(v, p.kinds[level]) for v, p in enumerate(self.parts) if level < len(p.kinds)]

    @property
    def levels(self):
        return max(len(p.kinds) for p in self.parts)

    def count(self, values, level=None):
        return sum(self.parts[v].count(values[v], k) for v, k in self._kinds(level))

    def pass_size(self, values, level=None):
        """The number of moves in one pass: the count, with unlimited kinds counted by
        ``sample_count``."""
        total = 0
        for v, k in self._kinds(level):
            c = self.parts[v].count(values[v], k)
            total += c if np.isfinite(c) else self.parts[v].sample_count(values[v], k)
        return total

    def candidates(self, code, values, size, rng, level=None, shuffle=False):
        """Moves of the solution ``code``: all of them when there are at most ``size``,
        otherwise ``size`` random ones. Returns (moves, codes of the neighbors)."""
        pairs = [(v, k) for v, k in self._kinds(level) if self.parts[v].count(values[v], k)]
        if not pairs:
            return [], np.zeros((0, len(code)))
        total = sum(self.parts[v].count(values[v], k) for v, k in pairs)
        if not np.isfinite(total):
            size = min(size, self.pass_size(values, level))
        groups = []
        if total <= size:
            for v, k in pairs:
                groups.append((v, k, self.parts[v].moves(values[v], k)))
        else:
            vs = sorted({v for v, _ in pairs})
            pick_v = np.asarray(vs)[rng.integers(len(vs), size=size)] if len(vs) > 1 else np.full(size, vs[0])
            for v in vs:
                ks = [k for w, k in pairs if w == v]
                n = int(np.sum(pick_v == v))
                pick_k = rng.integers(len(ks), size=n) if len(ks) > 1 else np.zeros(n, int)
                for i, k in enumerate(ks):
                    if m := int(np.sum(pick_k == i)):
                        groups.append((v, k, self.parts[v].sample(values[v], k, m, rng)))
        moves = [(v, k, m) for v, k, ms in groups for m in ms]
        codes = self.neighbors(code, values, groups)
        if total > size:  # drop repeated neighbors, keeping the first
            _, first = np.unique(codes, axis=0, return_index=True)
            keep = np.sort(first)
            moves, codes = [moves[i] for i in keep], codes[keep]
        if shuffle and len(moves) > 1:
            order = rng.permutation(len(moves))
            moves, codes = [moves[i] for i in order], codes[order]
        return moves, codes

    def neighbors(self, code, values, groups):
        """Codes of the neighbors for groups of (variable, kind, moves)."""
        out = []
        for v, k, ms in groups:
            a, b = self.slices[v]
            ys = self.parts[v].apply(values[v], k, ms)
            c = np.tile(np.asarray(code, dtype=float), (len(ms), 1))
            var = self.problem.vars[v]
            c[:, a:b] = var.encode(np.array(ys) if var.array_valued else ys)
            out.append(c)
        return np.concatenate(out) if out else np.zeros((0, len(code)))

    def attributes(self, values, moves):
        """(made, checked) attribute keys of each move, as (M, 2) arrays with -1 for none."""
        made, checked = np.full((len(moves), 2), -1, np.int64), np.full((len(moves), 2), -1, np.int64)
        groups = {}
        for i, (v, k, _) in enumerate(moves):
            groups.setdefault((v, k), []).append(i)
        for (v, k), idx in groups.items():
            a, c = self.parts[v].attributes(values[v], k, np.array([moves[i][2] for i in idx]))
            made[idx] = np.where(a >= 0, a * self.n_vars + v, -1)
            checked[idx] = np.where(c >= 0, c * self.n_vars + v, -1)
        return made, checked

    def random_moves(self, code, k, rng, distinct=True, level=None):
        """Apply ``k`` random moves one after another (VNS shaking) and return the new code.
        With ``distinct``, each move changes elements that earlier moves left alone, when one
        of 10 random moves does."""
        code = np.asarray(code, dtype=float)
        used = set()
        for _ in range(k):
            values = self.values(code)
            moves, codes = self.candidates(code, values, 10 if distinct else 1, rng, level, shuffle=True)
            if not moves:
                return code
            pick, keys = 0, set()
            for i, (v, kind, m) in enumerate(moves):  # the first move that leaves earlier changes alone
                t = self.parts[v].touched(values[v], kind, m[None, :])
                keys = set() if t is None else {(v, int(e)) for e in t[0] if e >= 0}
                if not distinct or not keys & used:
                    pick = i
                    break
            else:
                t = self.parts[moves[0][0]].touched(values[moves[0][0]], moves[0][1], moves[0][2][None, :])
                keys = set() if t is None else {(moves[0][0], int(e)) for e in t[0] if e >= 0}
            used |= keys
            code = codes[pick]
        return code
