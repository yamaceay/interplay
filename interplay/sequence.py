"""Bigger two-player trees, such as small poker games, through the sequence form.

As a payoff table, a tree needs one row per complete plan, and the number of plans grows
exponentially. The sequence form (von Stengel 1996; Koller, Megiddo and von Stengel 1996)
needs one row per *move in a situation*, so it is no bigger than the tree. If what one
player wins the other loses, optimal play is then a single linear program. Otherwise
Lemke's algorithm finds at least one equilibrium. ``subgame_perfect`` uses both by itself.

The result comes with its own proof: ``gap`` is what both players together could still gain
by switching to their best answers, found by a separate pass through the tree. 0 is exact.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
from scipy.linalg.blas import dger
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack

from .proof import _proof
from .traits import _named
from .tree import CHANCE, END, GameTree, _describe

MAX_LEMKE = 2_000             # rows of the tableau; Leduc poker has 1254 and takes a few seconds


def solve_zero_sum(tree: GameTree) -> dict:
    """Optimal play in a 2-player tree where the payoffs always add up to the same number.

    Returns ``value`` (what each player can guarantee, whatever the other does), one optimal
    ``plan``, the expected ``payoffs``, the ``proof`` (see proof.py) and the ``gap``,
    the sum of what both could gain. The value is unique, the plan may not be.
    A situation that a player's own plan rules out is missing from it.

    Optimal means nobody can gain against this plan. Unlike ``subgame_perfect``, it doesn't
    promise the best reaction to mistakes, in situations that the plans never lead to:
    ``trembling_hand`` does."""
    from .counterfactual import _Ends
    if tree.n != 2:
        raise ValueError(f"solve_zero_sum needs exactly 2 players, got {tree.n}")
    try:
        value, plan, gap = _optimal(_Part(tree))
    except NotZeroSum as e:
        raise ValueError(f"solve_zero_sum needs {e}") from None
    out = _describe(tree, plan)
    del out["outcomes"]
    ends = _Ends(tree)
    x = [p.weights(np.concatenate([[1.0], *(plan.get(q, np.full(n, 1 / n)) for q, n in zip(p.infos, p.n))])) for p in ends.players]
    return {"value": _named(tree, value), **out, "gap": gap, "proof": _proof(tree, "Nash", ends.could_gain(x)), **({"notes": tree.notes} if tree.notes else {})}


class NotZeroSum(ValueError):
    pass


class NotSolved(ValueError):
    pass


class _Part:
    """The sequence form of the part of a tree from ``root`` down to the nodes in ``values`` or the
    ends, in which only ``pair`` moves."""
    def __init__(self, tree: GameTree, root: int = 0, values: Mapping[int, np.ndarray] | None = None, pair=(0, 1)):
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
        self.luck, self.rows, self.cols, self.V, self.size = luck, rows, cols, V, size
        self.pay = V[:, list(pair)]
        self.scale = max(1.0, float(np.abs(self.pay).max()))
        self.parts = [[(q, start[q], len(tree.infos[q].actions), before[q]) for q in start if tree.infos[q].player == i] for i in pair]
        self.flows = [_flow(part, m) for part, m in zip(self.parts, size)]
        self.rows_needed = sum(size) + 2 * sum(f.shape[0] for f in self.flows)

    def matrix(self, pay):
        """[s, t] = sum of ``pay`` times luck over the ends that moves s and t lead to."""
        return coo_matrix((self.luck * pay, (self.rows, self.cols)), shape=self.size).tocsr()

    def solution(self, x, y):
        """(expected value for every player, {situation: probabilities}, gap) of two weight vectors."""
        (plan, x), (other, y) = _behavior(self.parts[0], x), _behavior(self.parts[1], y)
        A, B = self.matrix(self.pay[:, 0]), self.matrix(self.pay[:, 1])
        gap = (_best_answer(self.parts[0], A @ y) - x @ (A @ y)) + (_best_answer(self.parts[1], B.T @ x) - x @ (B @ y))
        return (self.luck * x[self.rows] * y[self.cols]) @ self.V, {**plan, **other}, float(max(gap, 0.0))


def _check_zero_sum(part: _Part):
    sums = part.pay.sum(axis=1)
    if np.ptp(sums) > 1e-9 * part.scale:
        raise NotZeroSum("payoffs that always add up to the same number; "
                         f"here the sum goes from {sums.min():g} to {sums.max():g}")


def _optimal(part: _Part):
    """Optimal play in a zero-sum part, by linear programming."""
    _check_zero_sum(part)
    A, (E, F), size = part.matrix(part.pay[:, 0]), part.flows, part.size
    # max v[0] so that E x = (1, 0, ...), F' v <= A' x, x >= 0; the multipliers are the other plan
    m, k = size[0], F.shape[0]
    cost = np.zeros(m + k)
    cost[m] = -1
    r = linprog(cost, A_ub=hstack([-A.T, F.T], format="csr"), b_ub=np.zeros(size[1]),
                A_eq=hstack([E, csr_matrix((E.shape[0], k))], format="csr"), b_eq=np.eye(E.shape[0])[0],
                bounds=[(0, None)] * m + [(None, None)] * k, method="highs")
    if r.status != 0:
        raise RuntimeError(f"the linear program failed: {r.message}")
    out = part.solution(r.x[:m], -r.ineqlin.marginals)
    if out[2] > 1e-6 * part.scale:
        raise RuntimeError(f"the solution is not accurate enough: gap {out[2]:g}")
    return out


def _lemke(part: _Part, starts: int | None = None, max_rows: int = MAX_LEMKE) -> list:
    """Nash equilibria of a part that need not be zero-sum: at least one, or ``NotSolved``.
    Koller, Megiddo and von Stengel (1996): best answers and probabilities form a linear
    complementarity problem that Lemke's algorithm always solves (in exact arithmetic) from any
    positive starting direction. Different directions often lead to different equilibria, so
    small parts get ``starts`` = 16 of them; large ones stop at the first success. Equilibria that
    reach every end equally often count as one: they differ only in situations nobody gets to."""
    (E, F), (m, n) = part.flows, part.size
    e, f = E.shape[0], F.shape[0]
    N = part.rows_needed
    if N > max_rows:
        raise NotSolved(f"a part of the tree needs {N} rows in Lemke's algorithm; the limit is {max_rows}. cfr finds approximate plans for such trees")
    several = N <= 200 if starts is None else starts > 1
    starts = starts or (16 if several else 4)
    spread = max(float(np.ptp(part.pay, axis=0).max()), 1e-12)
    # the method needs negative payoffs; shifting and scaling them changes nothing for the players
    A, B = (part.matrix((part.pay[:, i] - part.pay[:, i].max()) / spread - 1).toarray() for i in (0, 1))
    E, F = E.toarray(), F.toarray()
    # z = (x, y, p, -p, q, -q) >= 0, w = M z + b >= 0, and in each place one of z and w is 0
    M, b = np.zeros((N, N)), np.zeros(N)
    X, Y = slice(0, m), slice(m, m + n)
    P1, P2, Q1, Q2 = (slice(m + n + s, m + n + s + k) for s, k in ((0, e), (e, e), (2 * e, f), (2 * e + f, f)))
    M[X, Y], M[Y, X] = -A, -B.T
    M[X, P1], M[X, P2], M[P1, X], M[P2, X] = E.T, -E.T, -E, E
    M[Y, Q1], M[Y, Q2], M[Q1, Y], M[Q2, Y] = F.T, -F.T, -F, F
    b[P1.start], b[P2.start], b[Q1.start], b[Q2.start] = 1, -1, 1, -1
    rng, found, seen = np.random.default_rng(0), [], []
    for k in range(starts):
        z = _pivot(M, b, np.ones(N) if k == 0 else rng.exponential(size=N) + 1e-3)
        if z is not None:
            out = part.solution(z[X], z[Y])
            if out[2] <= 1e-6 * part.scale:
                # a player's own weights would not do: they ignore what the other never lets happen
                reach = z[X][part.rows] * z[Y][part.cols]
                if not any(np.abs(reach - other).max() < 1e-6 for other in seen):
                    seen.append(reach)
                    found.append(out)
                if not several:
                    break
    if not found:
        raise NotSolved(f"rounding errors were too large in Lemke's algorithm, from {starts} different starts")
    return found


def _pivot(M, b, d, tol=1e-10):
    """Lemke's algorithm with a lexicographic rule against cycling. Columns: w, z, z0, b."""
    N = len(b)
    T = np.asfortranarray(np.hstack([np.eye(N), -M, -d[:, None], b[:, None]]))
    basis = np.arange(N)

    def enter(row, col):
        T[row] /= T[row, col]
        factor = T[:, col].copy()
        factor[row] = 0
        dger(-1.0, factor, T[row].copy(), a=T, overwrite_a=True)  # T -= outer(factor, T[row]), in place
        T[:, col] = 0
        T[row, col] = 1
        out, basis[row] = basis[row], col
        return out

    def smallest(rows, by):
        """The row with the lexicographic minimum of (b, w columns) / ``by``."""
        for c in (2 * N + 1, *range(N)):
            if len(rows) == 1:
                break
            ratio = T[rows, c] / by
            keep = ratio <= ratio.min() + tol
            rows, by = rows[keep], by[keep]
        return rows[0]
    left = enter(smallest(np.arange(N), d), 2 * N)                # z0 comes in where b / d is lowest
    for _ in range(50 * N):
        col = left + N if left < N else left - N                 # the partner of what just left
        rows = np.flatnonzero(T[:, col] > 1e-9)
        if not len(rows):
            return None
        z0 = np.flatnonzero(basis[rows] == 2 * N)
        row = smallest(rows, T[rows, col])
        if len(z0) and T[rows[z0[0]], -1] / T[rows[z0[0]], col] <= T[row, -1] / T[row, col] + tol:
            row = rows[z0[0]]                                    # z0 can leave: done
        left = enter(row, col)
        if left == 2 * N:
            z = np.zeros(2 * N + 1)
            z[basis] = T[:, -1]
            return z[N:2 * N]
    return None


def _flow(part, size):
    """Row 0: no move yet has weight 1. Then per situation: its moves share the weight of the last one."""
    rows, cols, vals = [0], [0], [1.0]
    for row, (_, s, n, last) in enumerate(part, 1):
        rows += [row] * (n + 1)
        cols += [*range(s, s + n), last]
        vals += [1.0] * n + [-1.0]
    return coo_matrix((vals, (rows, cols)), shape=(len(part) + 1, size)).tocsr()


def _behavior(part, weights):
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
