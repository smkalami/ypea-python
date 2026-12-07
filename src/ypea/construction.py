"""Step by step construction of solutions from choice weights, for the ant colony algorithms.

Each supported variable (one row at a time for variables with ``count``) is a part with its
own weight table, one entry per choice an ant can make:

- Permutation and Selection: item j right after item i, (n + 1, n) with a start row
  ("successor"), (n, n) for a closed tour, or item at position, (k, n) ("position"). Each step
  adds an unused item.
- Integer and Binary: (components, values). One step picks a value for every component.
- BinarySelection: (n,). Each step adds an unused item, k times.
- Partition and BinaryPartition: (n, k). One step picks a group for every item.

Real and FixedSum variables have no discrete choices. Every choice an ant made is a flat index
into its part's table (``used``), so deposits and updates are the same for every type.
"""

from __future__ import annotations

import numpy as np

from .variables import BinarySelection, FixedSum, Integer, Partition, Permutation, Real, Selection, _ranks_to_codes

__all__ = []  # internal: the ant construction used by ACO and GRASP

MAX_TABLE = 10**7  # entries in one Integer weight table


def pick(w, allowed, r, greedy=None, rcl=None):
    """One choice per row of ``w`` (m, C), with probability proportional to the weight among the
    allowed choices (``r`` uniform in [0, 1), one per row), or the largest weight where ``greedy``
    is True (ties broken at random). Infinite weights share the choice among themselves, and
    a row whose allowed weights are all zero or not finite chooses uniformly among the
    allowed choices. With ``rcl``
    (alpha in [0, 1], GRASP), the choice is uniform among the allowed choices whose weight is
    at least w_max - alpha (w_max - w_min)."""
    # the checks below skip work in the common case (finite, nonnegative, some weight
    # positive in every row) and give the same numbers as the general path
    w = np.where(allowed, w, 0.0)
    if not np.isfinite(w).all():
        w = np.nan_to_num(w, nan=0.0, posinf=np.inf, neginf=0.0)
        inf = np.isinf(w)
        w = np.where(inf.any(axis=1, keepdims=True), inf.astype(float), np.maximum(w, 0.0))
    elif w.min() < 0:
        w = np.maximum(w, 0.0)
    top = w.max(axis=1, keepdims=True)
    if top.min() > 0:
        w = w / top  # no overflow in the sum
    else:
        w = np.where(top > 0, w / np.where(top > 0, top, 1.0), allowed.astype(float))
    if rcl is not None:  # the restricted candidate list, all equally likely
        hi = np.where(allowed, w, -np.inf).max(axis=1, keepdims=True)
        lo = np.where(allowed, w, np.inf).min(axis=1, keepdims=True)
        w = (allowed & (w >= hi - rcl * (hi - lo))).astype(float)
    cs = np.cumsum(w, axis=1)
    rows = np.arange(len(w))
    choice = np.minimum((cs <= (r * cs[:, -1])[:, None]).sum(axis=1), w.shape[1] - 1)
    miss = w[rows, choice] <= 0  # rounding at the end of the row
    if miss.any():
        choice[miss] = w.shape[1] - 1 - np.argmax(w[miss, ::-1] > 0, axis=1)
    if greedy is not None and greedy.any():  # the largest weight, ties broken at random with the same r
        top = w >= w.max(axis=1, keepdims=True)
        n_top = top.sum(axis=1)
        kth = np.minimum((r * n_top).astype(np.int64), n_top - 1)
        best = np.argmax(np.cumsum(top, axis=1) > kth[:, None], axis=1)
        choice = np.where(greedy, best, choice)
    return choice


class _Part:
    """One variable row: slice ``a:b`` of the code, a weight table of ``shape``, ``steps``
    choices per ant and ``choices`` (the mean number of options per step)."""

    mirror = False

    def __init__(self, var, a, b):
        self.var, self.a, self.b = var, a, b

    def heuristic(self, h):
        """The user's heuristic array as a full table (``user_shape``)."""
        return np.broadcast_to(np.asarray(h, dtype=float), self.user_shape).reshape(self.shape)

    def mirrored(self, idx):
        return idx


class _Sequence(_Part):
    def __init__(self, var, a, b, model, tour, order):
        super().__init__(var, a, b)
        self.n = var.n
        self.k = var.n if isinstance(var, Permutation) else var.k
        self.model, self.order = model, order
        self.tour = tour and model == "successor"
        self.closed = self.tour and self.k == self.n
        self.mirror = self.tour
        if model == "position":
            self.shape = self.user_shape = (self.k, self.n)
        else:
            self.user_shape = (self.n, self.n)
            self.shape = (self.n, self.n) if self.tour else (self.n + 1, self.n)
        self.steps = self.k
        self.choices = self.n - (self.k - 1) / 2

    def heuristic(self, h):
        h = np.broadcast_to(np.asarray(h, dtype=float), self.user_shape)
        return h if self.shape == self.user_shape else np.vstack([h, np.ones((1, self.n))])

    def mirrored(self, idx):
        if not self.tour:
            return idx
        i, j = np.divmod(idx, self.n)
        return np.concatenate([idx, j * self.n + i], axis=-1)

    def build(self, w, m, rng, q0, on_step, rcl=None):
        n, rows = self.n, np.arange(m)
        free = np.ones((m, n), bool)
        seq = np.empty((m, self.k), np.int64)
        if self.model == "position":
            pos = (np.argsort(rng.random((m, self.k)), axis=1) if self.order == "random"
                   else np.broadcast_to(np.arange(self.k), (m, self.k)))
            for s in range(self.k):
                p = pos[:, s]
                c = pick(w[p], free, rng.random(m), _greedy(rng, m, q0), rcl)
                seq[rows, p], free[rows, c] = c, False
                on_step(p * n + c)
            return seq
        start = 0
        cur = np.full(m, n)
        if self.tour:
            cur = rng.integers(n, size=m)
            seq[:, 0], free[rows, cur], start = cur, False, 1
        for s in range(start, self.k):
            c = pick(w[cur], free, rng.random(m), _greedy(rng, m, q0), rcl)
            on_step(cur * n + c)
            seq[:, s], free[rows, c], cur = c, False, c
        if self.closed:
            on_step(cur * n + seq[:, 0])
        return seq

    def codes(self, seq):
        return _ranks_to_codes(seq, self.n)

    def used(self, code):
        seq = np.argsort(code, axis=1, kind="stable")[:, :self.k]
        n = self.n
        if self.model == "position":
            return np.arange(self.k) * n + seq
        if self.closed:
            return seq * n + np.roll(seq, -1, axis=1)
        if self.tour:
            return seq[:, :-1] * n + seq[:, 1:]
        prev = np.concatenate([np.full((len(seq), 1), n), seq[:, :-1]], axis=1)
        return prev * n + seq


class _Values(_Part):
    def __init__(self, var, a, b, who="An ant colony algorithm"):
        super().__init__(var, a, b)
        self.width = (var.ub - var.lb + 1).ravel()
        d, top = len(self.width), int(self.width.max())
        if d * top > MAX_TABLE:
            raise ValueError(f"{who}: the integer variable {var.name!r} has too many values for a "
                             f"construction table ({d} components x {top} values). Use a smaller range, or "
                             f"an algorithm that searches the codes, such as GA or DE.")
        self.shape = (d, top)
        self.user_shape = (*var.shape, top)
        self.allowed = np.arange(top) < self.width[:, None]
        self.steps = d
        self.choices = float(self.width.mean())

    def build(self, w, m, rng, q0, on_step, rcl=None):
        d, top = self.shape
        c = pick(np.broadcast_to(w, (m, d, top)).reshape(m * d, top),
                 np.broadcast_to(self.allowed, (m, d, top)).reshape(m * d, top),
                 rng.random(m * d), _greedy(rng, m * d, q0), rcl).reshape(m, d)
        on_step(np.arange(d) * top + c)
        return c

    def codes(self, c):
        return (c + 0.5) / self.width

    def used(self, code):
        c = np.minimum(np.floor(code * self.width).astype(np.int64), self.width - 1)
        return np.arange(len(self.width)) * self.shape[1] + c


class _Subset(_Part):
    def __init__(self, var, a, b):
        super().__init__(var, a, b)
        self.n, self.k = var.n, var.k
        self.shape = self.user_shape = (self.n,)
        self.steps = self.k
        self.choices = self.n - (self.k - 1) / 2

    def build(self, w, m, rng, q0, on_step, rcl=None):
        rows = np.arange(m)
        free = np.ones((m, self.n), bool)
        items = np.empty((m, self.k), np.int64)
        wm = np.broadcast_to(w, (m, self.n))
        for s in range(self.k):
            c = pick(wm, free, rng.random(m), _greedy(rng, m, q0), rcl)
            items[:, s], free[rows, c] = c, False
            on_step(c)
        return items

    def codes(self, items):
        return _ranks_to_codes(items, self.n)

    def used(self, code):
        return np.argsort(code, axis=1, kind="stable")[:, :self.k]


class _Groups(_Part):
    def __init__(self, var, a, b):
        super().__init__(var, a, b)
        self.n, self.k = var.n, var.k
        self.shape = self.user_shape = (self.n, self.k)
        self.steps = self.n
        self.choices = float(self.k)

    def build(self, w, m, rng, q0, on_step, rcl=None):
        n, k = self.shape
        g = pick(np.broadcast_to(w, (m, n, k)).reshape(m * n, k), np.ones((m * n, k), bool),
                 rng.random(m * n), _greedy(rng, m * n, q0), rcl).reshape(m, n)
        on_step(np.arange(n) * k + g)
        return g

    def codes(self, g):
        # items of group j sort between separators j and j + 1 (keys j / k), in index order
        return np.hstack([(g + 0.5) / self.k, np.broadcast_to(np.arange(1, self.k) / self.k, (len(g), self.k - 1))])

    def used(self, code):
        order = np.argsort(code, axis=1, kind="stable")
        group = np.empty(code.shape, np.int64)
        np.put_along_axis(group, order, np.cumsum(order >= self.n, axis=1), axis=1)
        return np.arange(self.n) * self.k + group[:, :self.n]


def _greedy(rng, m, q0):
    if q0 >= 1:
        return np.ones(m, bool)
    return rng.random(m) < q0 if q0 > 0 else None


class Construction:
    """The parts of a problem and their tables.

    Parameters
    ----------
    problem : the problem. Real and FixedSum variables raise a ValueError.
    pheromone : "successor" or "position", the table of Permutation and Selection variables
    tour : closed tours for the successor table: a random first item, the closing pair, and
        every pair counted in both directions
    order : "random" or "fixed", the order in which an ant fills the positions
    """

    def __init__(self, problem, pheromone="successor", tour=False, order="random", algorithm=None):
        self.problem = problem
        who = algorithm or "The ant colony algorithms and GRASP"  # named in the error messages
        self.parts, self.names = [], []
        for var, a, b in zip(problem.vars, problem._slices[:-1], problem._slices[1:], strict=True):
            if isinstance(var, (Real, FixedSum)):
                raise ValueError(f"{who} builds discrete solutions and does not accept the {type(var).__name__} "
                                 f"variable {var.name!r}. For real or fixed-sum variables use ACOR, L-SHADE, DE "
                                 f"or GA, or a local search method.")
            if isinstance(var, Integer):
                self.parts.append(_Values(var, a, b, who))
                self.names.append(var.name)
                continue
            for r in range(var.rows):
                lo = a + r * var.row_code_size
                hi = lo + var.row_code_size
                if isinstance(var, (Permutation, Selection)):
                    part = _Sequence(var, lo, hi, pheromone, tour, order)
                elif isinstance(var, BinarySelection):
                    part = _Subset(var, lo, hi)
                elif isinstance(var, Partition):
                    part = _Groups(var, lo, hi)
                else:
                    raise ValueError(f"{var.name}: unsupported variable type {type(var).__name__}")
                part.row = r
                self.parts.append(part)
                self.names.append(var.name)
        self.steps = sum(p.steps for p in self.parts)
        self.choices = sum(p.steps * p.choices for p in self.parts) / self.steps

    def heuristic(self, heuristic):
        """One table per part from ``heuristic`` (None or a dict of variable name to an array of
        the variable's table shape, with an extra first axis of ``count`` for one per row)."""
        heuristic = heuristic or {}
        unknown = set(heuristic) - set(self.names)
        if unknown:
            raise ValueError(f"heuristic names unknown variables: {sorted(unknown)}")
        out = []
        for name, part in zip(self.names, self.parts, strict=True):
            if name not in heuristic:
                out.append(np.ones(part.shape))
                continue
            h = np.asarray(heuristic[name], dtype=float)
            var = part.var
            if getattr(var, "count", None) and h.ndim == len(part.user_shape) + 1:
                h = h[part.row]
            try:
                h = part.heuristic(h)
            except ValueError:
                raise ValueError(f"heuristic[{name!r}] must have shape {part.user_shape}, got {h.shape}") from None
            if np.any(np.isnan(h)) or np.any(h < 0):
                raise ValueError(f"heuristic[{name!r}] must be nonnegative")
            out.append(h)
        return out

    def build(self, weights, m, rng, q0=0.0, on_step=None, rcl=None):
        """Codes of ``m`` new solutions. ``on_step(i, idx)`` sees the table indices (m, ...) chosen
        in part i at each step (both directions for tours). ``rcl`` is GRASP's alpha (see ``pick``)."""
        X = np.zeros((m, self.problem.code_size))
        for i, (part, w) in enumerate(zip(self.parts, weights, strict=True)):
            def hook(idx, i=i, part=part):
                if on_step:
                    on_step(i, part.mirrored(idx.reshape(len(idx), -1)))
            X[:, part.a:part.b] = part.codes(part.build(w, m, rng, q0, hook, rcl))
        return X

    def used(self, X):
        """Table indices (n, ...) of the choices that build each row of ``X``, per part (both
        directions for tours)."""
        X = np.atleast_2d(X)
        return [part.mirrored(part.used(X[:, part.a:part.b])) for part in self.parts]
