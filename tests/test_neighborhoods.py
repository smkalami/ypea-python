"""Neighborhoods keep the invariants of their variable types."""

import numpy as np
import pytest

import ypea
from ypea.neighborhoods import ProblemNeighborhood, neighborhood

VARS = [
    ypea.Permutation("p", 6),
    ypea.Permutation("pc", 5, count=2),
    ypea.Integer("i", 4, lb=[0, -2, 3, 5], ub=[3, 2, 3, 9]),
    ypea.Binary("b", 5),
    ypea.Real("r", 3, lb=-1, ub=[1, 2, 3]),
    ypea.Selection("s", 7, 3),
    ypea.BinarySelection("bs", 6, 2),
    ypea.Partition("pt", 6, 3),
    ypea.Partition("ptc", 4, 2, count=2),
    ypea.BinaryPartition("bp", 5, 3),
    ypea.FixedSum("f", 4, target=2.0),
    ypea.FixedSum("fa", (2, 3), target=[1.0, 2.0], axis=1),
]


def same(var, a, b):
    if var.array_valued:
        return np.allclose(a, b)
    if getattr(var, "count", None) is not None:
        return all(same(type(var)("t", var.n, var.k), x, y) for x, y in zip(a, b, strict=True))
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def valid(var, y):
    """y is a value of var: encoding and decoding it gives it back."""
    back = var.decode(var.encode(np.array([y]) if var.array_valued else [y]))[0]
    return same(var, back, y)


@pytest.mark.parametrize("var", VARS, ids=[v.name for v in VARS])
def test_moves_keep_the_type(var):
    rng = np.random.default_rng(0)
    nb = neighborhood(var)
    for _ in range(5):
        x = var.sample(rng)
        for kind in nb.kinds:
            n = nb.count(x, kind)
            if np.isfinite(n):
                moves = nb.moves(x, kind)
                assert len(moves) == n, kind
                ys = nb.apply(x, kind, moves)
                assert all(valid(var, y) and not same(var, y, x) for y in ys), kind
                if isinstance(var, ypea.Permutation | ypea.Integer) and var.name != "pc":
                    # distinct neighbors
                    flat = np.array([np.ravel(y) for y in ys])
                    assert len(np.unique(flat, axis=0)) == n, kind
            moves = nb.sample(x, kind, 30, rng)
            ys = nb.apply(x, kind, moves)
            if n == 0:  # for example every item in one group: no swap
                assert len(ys) == 0
                continue
            assert len(ys) == 30 and all(valid(var, y) for y in ys), kind
            made, checked = nb.attributes(x, kind, moves)
            assert made.shape == checked.shape == (30, 2)


def test_tabu_attributes_undo_a_move():
    var = ypea.Permutation("p", 6)
    nb = neighborhood(var, inversion_attribute="positions")
    x = np.array([3, 1, 4, 0, 5, 2])
    for kind in nb.kinds:
        moves = nb.moves(x, kind)
        made, _ = nb.attributes(x, kind, moves)
        for m, mk in zip(moves, made, strict=True):
            y = nb.apply(x, kind, m[None])[0]
            # the reverse move from y is forbidden by what the move made tabu
            back = [r for r in nb.moves(y, kind) if np.array_equal(nb.apply(y, kind, r[None])[0], x)]
            assert back
            _, chk = nb.attributes(y, kind, np.array(back))
            assert any(set(c[c >= 0]) & set(mk[mk >= 0]) for c in chk), kind


def test_edge_attributes_of_inversion():
    nb = neighborhood(ypea.Permutation("t", 6))
    x = np.arange(6)
    made, checked = nb.attributes(x, "inversion", np.array([[0, 1, 3]]))  # row 0, reverse 1..3
    edge = lambda u, v: 36 + min(u, v) * 6 + max(u, v)  # noqa: E731
    assert set(made[0]) == {edge(0, 1), edge(3, 4)} and set(checked[0]) == {edge(0, 3), edge(1, 4)}


def test_problem_neighborhood_mixed():
    p = ypea.Problem([ypea.Permutation("p", 5), ypea.Real("x", 2), ypea.Binary("b", 3)], lambda s: 0.0)
    nb = ProblemNeighborhood(p)
    rng = np.random.default_rng(1)
    code = rng.random(p.code_size)
    values = nb.values(code)
    total = nb.count(values)
    assert total == 10 + 16 + 10 + 4 + 3  # swap, insertion, inversion, coordinate, flip
    moves, codes = nb.candidates(code, values, 1000, rng)
    assert len(moves) == total == len(codes)
    moves, codes = nb.candidates(code, values, 20, rng)
    assert len(moves) == len(codes) <= 20 and len(np.unique(codes, axis=0)) == len(codes)
    made, checked = nb.attributes(values, moves)
    assert made.shape == (len(moves), 2)
    y = nb.random_moves(code, 3, rng)
    assert y.shape == code.shape
    assert nb.levels == 3 and nb.count(values, level=2) == 10


def test_studio_rng_draws_only():
    p = ypea.Problem([ypea.Partition("g", 6, 3), ypea.FixedSum("f", 4)], lambda s: 0.0)
    nb = ProblemNeighborhood(p)
    rng = ypea.StudioRng(3)
    code = rng.random(p.code_size)
    moves, codes = nb.candidates(code, nb.values(code), 10, rng)
    assert len(codes) and nb.random_moves(code, 4, rng).shape == code.shape
