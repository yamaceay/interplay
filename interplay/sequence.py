"""Bigger zero-sum trees, such as small poker games, through the sequence form.

As a payoff table, a tree needs one row per complete plan, and the number of plans grows
exponentially. The sequence form (von Stengel 1996; Koller, Megiddo and von Stengel 1996)
needs one row per *move in a situation*, so it is no bigger than the tree. If what one
player wins the other loses, optimal play is then a single linear program.

The result comes with its own proof: ``gap`` is what both players together could still gain
by switching to their best answers, found by a separate pass through the tree. 0 is exact.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack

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
    ends = [k for k, x in enumerate(tree.nodes) if x.player == END]
    sums = tree.U[ends].sum(axis=1)
    scale = max(1.0, float(np.abs(tree.U[ends]).max()))
    if np.ptp(sums) > 1e-9 * scale:
        raise ValueError("solve_zero_sum needs payoffs that always add up to the same number; "
                         f"here the sum goes from {sums.min():g} to {sums.max():g}")
    total = float(sums.mean())

    # a sequence is a player's last move: 0 = none yet, start[q] + a = action a in situation q
    start, size = {}, [1, 1]
    for q, info in enumerate(tree.infos):
        start[q] = size[info.player]
        size[info.player] += len(info.actions)
    before = [start[info.before[-1][0]] + info.before[-1][1] if info.before else 0 for info in tree.infos]
    A = _payoffs(tree, start, size)
    E, F = (_flow(tree, i, start, before, size[i]) for i in (0, 1))

    # max v[0] so that E x = (1, 0, ...), F' v <= A' x, x >= 0; the multipliers are the other plan
    m, k = size[0], F.shape[0]
    cost = np.zeros(m + k)
    cost[m] = -1
    r = linprog(cost, A_ub=hstack([-A.T, F.T], format="csr"), b_ub=np.zeros(size[1]),
                A_eq=hstack([E, csr_matrix((E.shape[0], k))], format="csr"), b_eq=np.eye(E.shape[0])[0],
                bounds=[(0, None)] * m + [(None, None)] * k, method="highs")
    if r.status != 0:
        raise RuntimeError(f"the linear program failed: {r.message}")
    plan, x = _behaviour(tree, 0, r.x[:m], start, before)
    other, y = _behaviour(tree, 1, -r.ineqlin.marginals, start, before)
    plan.update(other)
    best = _best_answer(tree, 0, A @ y, start, before)            # the most player 0 can get against y
    worst = -_best_answer(tree, 1, -(A.T @ x), start, before)     # the least x guarantees
    gap = best - worst
    if gap > 1e-6 * scale:
        raise RuntimeError(f"the solution is not accurate enough: gap {gap:g}")
    value = float(x @ (A @ y))
    out = _describe(tree, plan)
    del out["outcomes"]
    return {"value": dict(zip(tree.players, (value, total - value))), **out, "gap": float(max(gap, 0.0)),
            **({"notes": [tree.note]} if tree.note else {})}


def _payoffs(tree, start, size):
    """A[s, t] = the first player's payoff at the ends that moves s and t lead to, times luck."""
    rows, cols, vals, stack = [], [], [], [(0, 1.0, (0, 0))]
    while stack:
        k, p, own = stack.pop()
        x = tree.nodes[k]
        if x.player == END:
            rows.append(own[0])
            cols.append(own[1])
            vals.append(p * tree.U[k, 0])
        elif x.player == CHANCE:
            stack += [(c, p * q, own) for c, q in zip(x.children, x.probs)]
        else:
            s = start[x.info]
            stack += [(c, p, (s + a, own[1]) if x.player == 0 else (own[0], s + a)) for a, c in enumerate(x.children)]
    return coo_matrix((vals, (rows, cols)), shape=size).tocsr()


def _flow(tree, i, start, before, size):
    """Row 0: no move yet has weight 1. Then per situation: its moves share the weight of the last one."""
    rows, cols, vals, row = [0], [0], [1.0], 0
    for q, info in enumerate(tree.infos):
        if info.player == i:
            row += 1
            n = len(info.actions)
            rows += [row] * (n + 1)
            cols += [*range(start[q], start[q] + n), before[q]]
            vals += [1.0] * n + [-1.0]
    return coo_matrix((vals, (rows, cols)), shape=(row + 1, size)).tocsr()


def _mine(tree, i):
    """A player's situations, earlier ones first."""
    return sorted((q for q, info in enumerate(tree.infos) if info.player == i), key=lambda q: len(tree.infos[q].before))


def _behaviour(tree, i, weights, start, before):
    """Probabilities per situation, without solver noise, and the exact weights they imply."""
    plan, clean = {}, np.zeros(len(weights))
    clean[0] = 1.0
    for q in _mine(tree, i):
        if clean[before[q]] <= 1e-9:
            continue
        s = slice(start[q], start[q] + len(tree.infos[q].actions))
        w = np.maximum(weights[s], 0.0)
        w = np.where(w > 1e-9 * w.sum(), w, 0.0)
        plan[q] = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
        clean[s] = clean[before[q]] * plan[q]
    return plan, clean


def _best_answer(tree, i, gains, start, before):
    worth = np.array(gains, float)
    for q in _mine(tree, i)[::-1]:
        worth[before[q]] += worth[start[q]:start[q] + len(tree.infos[q].actions)].max()
    return float(worth[0])
