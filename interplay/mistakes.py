"""Good play after mistakes: the trembling hand (Selten 1975).

``subgame_perfect`` and ``solve_zero_sum`` leave a gap where moves are hidden. A plan can be
careless, or even an empty threat, in situations that nobody is supposed to reach. Here every
action happens with a small probability ``slip``, by mistake. So every situation is reached,
and everybody has to do well in each of them.

Players expect slips from everybody, including their own later ones (Selten's extensive-form
perfection). So somebody may avoid a good move for fear of spoiling it later. Quasi-perfect
equilibrium (van Damme 1984), where players trust their own later play, is not implemented.

The method is the sequence form with a floor under every action (Farina and Gatti 2017):
a linear program for zero-sum trees, Lemke's algorithm for others. The proof is
``worst_regret``: the most that changing one action would bring in any single situation, once
the player is there. The usual gap would not do, because it hardly notices rare situations.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix

from .counterfactual import _Ends
from .sequence import MAX_LEMKE, NotSolved, NotZeroSum, _lemke, _optimal, _Part
from .traits import _named
from .tree import GameTree, _said


def trembling_hand(tree: GameTree, slip: float = 0.001) -> dict:
    """Equilibria of a 2-player tree in which every action also happens by mistake, with
    probability ``slip`` each time.

    Each of the ``equilibria`` has the ``plan`` (what players mean to do, in *every* situation), the
    ``payoffs`` if nobody happens to slip, the ``gap`` (what both together could gain by deviating
    if nobody ever slipped; it goes to 0 with ``slip``) and ``worst_regret``, which is 0 up to
    rounding. For zero-sum and for large trees there is one equilibrium, for others there may be
    several, and more may exist.

    Empty threats don't survive this, even where moves are hidden. The smaller ``slip``, the
    closer to play without mistakes, but the harder the numbers: if they get too hard, this
    raises an error instead of returning a doubtful plan."""
    return _trembling(tree, slip, MAX_LEMKE)


def _trembling(tree, slip, max_rows) -> dict:
    if tree.n != 2:
        raise ValueError(f"trembling_hand needs exactly 2 players, got {tree.n}")
    most = max((len(x.actions) for x in tree.infos), default=1)
    if isinstance(slip, bool) or not isinstance(slip, (int, float, np.number)) or not 0 < slip < 1 / most:
        raise ValueError(f"slip must be above 0 and below 1/{most} (some situation has {most} actions), got {slip!r}")
    part = _Slippery(tree, float(slip))
    try:
        found = [_optimal(part)]
    except (NotZeroSum, RuntimeError):
        try:
            found = _lemke(part, max_rows=max_rows)
        except NotSolved as e:
            raise ValueError(f"no reliable plan for slip = {slip:g}; a larger slip may work ({e})") from None
    return {"slip": float(slip), "equilibria": [
        {"plan": _said(tree, plan), **part.without_slips(plan), "worst_regret": worst} for _, plan, worst in found],
        **({"notes": [tree.note]} if tree.note else {})}


class _Slippery(_Part):
    """The sequence form in terms of what players *mean* to do: real weights = mix @ meant weights."""
    def __init__(self, tree: GameTree, slip: float):
        super().__init__(tree)
        self.tree, self.slip, self.ends = tree, slip, _Ends(tree)
        self.mix = [_mix(part, m, slip) for part, m in zip(self.parts, self.size)]
        self.flows = [(f @ r).tocsr() for f, r in zip(self.flows, self.mix)]

    def matrix(self, pay):
        return (self.mix[0].T @ super().matrix(pay) @ self.mix[1]).tocsr()

    def solution(self, x, y):
        """(expected value for every player, {situation: what is meant}, worst regret)."""
        plan = {}
        for part, meant in zip(self.parts, (x, y)):
            for q, s, n, _ in part:
                w = np.maximum(meant[s:s + n], 0.0)
                w = np.where(w > 1e-9 * w.sum(), w, 0.0)
                plan[q] = w / w.sum() if w.sum() > 0 else np.full(n, 1 / n)
        ends = self.ends
        meant = self._sigma(plan, 0.0)
        real = self._sigma(plan, self.slip)
        x = [p.weights(s) for p, s in zip(ends.players, real)]
        worst = 0.0
        for i, p in enumerate(ends.players):
            if not len(p.n):
                continue
            worth, reach = p.values(ends.gains(x, i), real[i])[1], p.values(ends.gains(x, i, np.ones(len(ends.U))), real[i])[1]
            best = np.maximum.reduceat(worth[1:], p.first - 1) - np.add.reduceat((worth * meant[i])[1:], p.first - 1)
            worst = max(worst, float((best / reach[p.first]).max()))
        return ends.payoffs(x, ends.U), plan, worst

    def _sigma(self, plan, slip):
        out = []
        for p in self.ends.players:
            s = np.ones(p.size)
            for q, a, n in zip(p.infos, p.first, p.n):
                s[a:a + n] = slip + (1 - n * slip) * plan[q]
            out.append(s)
        return out

    def without_slips(self, plan):
        ends, tree = self.ends, self.tree
        x = [p.weights(s) for p, s in zip(ends.players, self._sigma(plan, 0.0))]
        out = {"payoffs": _named(tree, ends.payoffs(x, tree.material[ends.ends]))}
        if not np.array_equal(tree.U, tree.material):
            out["adjusted_payoffs"] = _named(tree, ends.payoffs(x, ends.U))
        return {**out, "gap": float(ends.could_gain(x).sum())}


def _mix(part, size, slip):
    """A move really happens if it is meant, or by a slip after the move before it really happened."""
    rows, cols, vals, chain = [0], [0], [1.0], {0: [(0, 1.0)]}
    for _, s, n, last in part:
        inherited = [(c, slip * v) for c, v in chain[last]]
        for k in range(s, s + n):
            chain[k] = [(k, 1.0), *inherited]
            rows += [k] * len(chain[k])
            cols += [c for c, _ in chain[k]]
            vals += [v for _, v in chain[k]]
    return coo_matrix((vals, (rows, cols)), shape=(size, size)).tocsr()
