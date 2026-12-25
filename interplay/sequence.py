"""Bigger zero-sum trees, such as small poker games, through the sequence form.

As a payoff table, a tree needs one row per complete plan, and the number of plans grows
exponentially. The sequence form (von Stengel 1996; Koller, Megiddo and von Stengel 1996)
needs one row per *move in a situation*, so it is no bigger than the tree. If what one
player wins the other loses, optimal play is then a single linear program.

The result comes with its own proof: ``gap`` is what both players together could still gain
by switching to their best answers, found by a separate pass through the tree. 0 is exact.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack

from .traits import _named
from .tree import CHANCE, END, GameTree, _describe


def solve_zero_sum(tree: GameTree) -> dict:
    """Optimal play in a 2-player tree where the payoffs always add up to the same number.

    Returns ``value`` (what each player can guarantee, whatever the other does), one optimal
    ``plan``, the expected ``payoffs`` and the ``gap``. The value is unique, the plan may not be.
    A situation that a player's own plan rules out is missing from it.

    Optimal means nobody can gain against this plan. Unlike ``subgame_perfect``, it doesn't
    promise the best reaction to mistakes, in situations that the plans never lead to."""
    if tree.n != 2:
        raise ValueError(f"solve_zero_sum needs exactly 2 players, got {tree.n}")
    try:
        value, plan, gap = _optimal(tree)
    except NotZeroSum as e:
        raise ValueError(f"solve_zero_sum needs {e}") from None
    out = _describe(tree, plan)
    del out["outcomes"]
    return {"value": _named(tree, value), **out, "gap": gap, **({"notes": [tree.note]} if tree.note else {})}


class NotZeroSum(ValueError):
    pass


def _optimal(tree: GameTree, root: int = 0, values: Mapping[int, np.ndarray] | None = None, pair=(0, 1)):
    """(expected value for every player, {situation: probabilities}, gap) for the part of the tree
    from ``root`` down to the nodes in ``values`` or the ends, in which only ``pair`` moves."""
    # a sequence is a player's last move in this part: 0 = none yet, start[q] + a = action a in situation q
    values, start, before, size, leaves = values or {}, {}, {}, [1, 1], []
    stack = [(root, 1.0, (0, 0))]
    while stack:
        k, p, own = stack.pop()
        x = tree.nodes[k]
        if k in values or x.player == END:
            leaves.append((*own, p, values.get(k, tree.U[k])))
        elif x.player == CHANCE:
            stack += [(c, p * q, own) for c, q in zip(x.children, x.probs)]
        else:
            i = pair.index(x.player)
            if x.info not in start:
                start[x.info], before[x.info] = size[i], own[i]
                size[i] += len(x.children)
            s = start[x.info]
            stack += [(c, p, (s + a, own[1]) if i == 0 else (own[0], s + a)) for a, c in enumerate(x.children)]
    rows, cols, luck = (np.array(z) for z in list(zip(*leaves))[:3])
    V = np.array([v for *_, v in leaves])
    sums, scale = V[:, list(pair)].sum(axis=1), max(1.0, float(np.abs(V[:, list(pair)]).max()))
    if np.ptp(sums) > 1e-9 * scale:
        raise NotZeroSum("payoffs that always add up to the same number; "
                         f"here the sum goes from {sums.min():g} to {sums.max():g}")
    A = coo_matrix((luck * V[:, pair[0]], (rows, cols)), shape=size).tocsr()
    parts = [[(q, start[q], len(tree.infos[q].actions), before[q]) for q in start if tree.infos[q].player == i] for i in pair]
    E, F = (_flow(part, m) for part, m in zip(parts, size))

    # max v[0] so that E x = (1, 0, ...), F' v <= A' x, x >= 0; the multipliers are the other plan
    m, k = size[0], F.shape[0]
    cost = np.zeros(m + k)
    cost[m] = -1
    r = linprog(cost, A_ub=hstack([-A.T, F.T], format="csr"), b_ub=np.zeros(size[1]),
                A_eq=hstack([E, csr_matrix((E.shape[0], k))], format="csr"), b_eq=np.eye(E.shape[0])[0],
                bounds=[(0, None)] * m + [(None, None)] * k, method="highs")
    if r.status != 0:
        raise RuntimeError(f"the linear program failed: {r.message}")
    plan, x = _behaviour(parts[0], r.x[:m])
    other, y = _behaviour(parts[1], -r.ineqlin.marginals)
    # the most the first player can get against y, minus the least x guarantees
    gap = _best_answer(parts[0], A @ y) + _best_answer(parts[1], -(A.T @ x))
    if gap > 1e-6 * scale:
        raise RuntimeError(f"the solution is not accurate enough: gap {gap:g}")
    return (luck * x[rows] * y[cols]) @ V, {**plan, **other}, float(max(gap, 0.0))


def _flow(part, size):
    """Row 0: no move yet has weight 1. Then per situation: its moves share the weight of the last one."""
    rows, cols, vals = [0], [0], [1.0]
    for row, (_, s, n, last) in enumerate(part, 1):
        rows += [row] * (n + 1)
        cols += [*range(s, s + n), last]
        vals += [1.0] * n + [-1.0]
    return coo_matrix((vals, (rows, cols)), shape=(len(part) + 1, size)).tocsr()


def _behaviour(part, weights):
    """Probabilities per situation, without solver noise, and the exact weights they imply."""
    plan, clean = {}, np.zeros(len(weights))
    clean[0] = 1.0
    for q, s, n, last in part:                                    # earlier situations come first
        if clean[last] <= 1e-9:
            continue
        w = np.maximum(weights[s:s + n], 0.0)
        w = np.where(w > 1e-9 * w.sum(), w, 0.0)
        plan[q] = w / w.sum() if w.sum() > 0 else np.full(n, 1 / n)
        clean[s:s + n] = clean[last] * plan[q]
    return plan, clean


def _best_answer(part, gains):
    worth = np.array(gains, float)
    for _, s, n, last in part[::-1]:
        worth[last] += worth[s:s + n].max()
    return float(worth[0])
