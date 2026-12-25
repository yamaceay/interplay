"""Pareto trade-offs: pick the outcome that favors player a or player b by a
tunable amount, without ever leaving the Pareto frontier.

The hyperparameter ``alpha`` in [0, 1] says how much the first named player is
favored: alpha = 1 is the best outcome for player a (ties broken in b's
favor), alpha = 0 the best for b, alpha = 0.5 the balanced compromise.

Which outcomes are allowed (``over``):

  * ``"CE"`` / ``"CCE"``: correlated / coarse correlated equilibria (a convex
    polytope, so every frontier point is reachable and the answer moves
    continuously with alpha);
  * ``"nash"``: Nash equilibria (pure for any n; plus mixed ones from support
    enumeration in 2-player games);
  * ``"pure"``: all pure profiles (no incentive constraints, i.e. the social
    planner's view).

Method: weighted Chebyshev scalarization on payoffs normalized to the range
each player can get inside the allowed set,

    minimize  max_i  w_i * (ideal_i - u_i) / range_i,

followed by a second stage that maximizes the sum of normalized payoffs while
keeping the first-stage value. The second stage is what guarantees the result
is Pareto-optimal (not just weakly) among the allowed outcomes, for every player,
including players with zero weight.

``alpha`` is relative to the set. Both ends of each player's scale (``ideal`` and
``worst`` in the result) are the best and worst payoff inside ``over``, so one very bad
equilibrium moves the answer, and alpha = 0.75 over "CE" and over "pure" are different
compromises. Compare the payoffs, not the alphas. ``bargaining_solution`` measures gains
from a fixed fallback point instead, which a bad outcome in the set cannot move.

Weighted sums are deliberately not used:
on a polytope they jump between vertices, and on finite sets they miss
non-supported frontier points.
"""
from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

from .deviation import lp
from .equilibria import ce_polytope, pure_nash, support_enumeration
from .game import Game

Over = Literal["CE", "CCE", "nash", "pure"]
_EPS = 1e-9


# ------------------------------------------------------------------ helpers
def _weights(game: Game, alpha: float, players: Sequence[int], weights) -> np.ndarray:
    if weights is not None:
        w = np.asarray(weights, float)
        if w.shape != (game.n,) or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0:
            raise ValueError(f"weights must be {game.n} non-negative numbers, not all zero")
        return w / w.sum()
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    a, b = _players(game, players)
    w = np.zeros(game.n)
    w[a], w[b] = alpha, 1.0 - alpha
    return w


def _players(game: Game, players: Sequence[int]) -> tuple[int, int]:
    if len(players) != 2 or len(set(players)) != 2 or not all(0 <= p < game.n for p in players):
        raise ValueError(f"players must be two distinct indices in 0..{game.n - 1}")
    return int(players[0]), int(players[1])


def _pareto_mask(V: np.ndarray, tol: float = _EPS) -> np.ndarray:
    keep = np.ones(len(V), bool)
    for k in range(len(V)):
        dom = np.all(V >= V[k] - tol, axis=1) & np.any(V > V[k] + tol, axis=1)
        keep[k] = not dom.any()
    return keep


def _range(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    r = hi - lo
    return np.where(r > _EPS, r, 1.0)


def _named(game: Game, v) -> dict[str, float]:
    return {p: float(x) + 0.0 for p, x in zip(game.players, v)}


# ----------------------------------------------------- polytope (CE/CCE/hull)
class _Polytope:
    def __init__(self, game: Game, kind: str):
        self.game = game
        if kind == "hull":                                # every lottery over profiles
            self.N = int(np.prod(game.shape))
            self.A, self.b = np.zeros((0, self.N)), np.zeros(0)
        else:
            self.A, self.b, self.N = ce_polytope(game, kind)
        self.Uf = game.U.reshape(self.N, game.n)          # (N, n)

    def solve(self, c_mu, c_t=0.0, extra_A=None, extra_b=None, with_t=False, maximize=True):
        N = self.N
        nv = N + (1 if with_t else 0)
        A = np.c_[self.A, np.zeros((len(self.A), nv - N))]
        b = self.b
        if extra_A is not None:
            A, b = np.r_[A, extra_A], np.r_[b, extra_b]
        c = np.r_[c_mu, [c_t] if with_t else []]
        bounds = [(0, 1)] * N + ([(None, None)] if with_t else [])
        res = lp(c, A, b, np.r_[np.ones(N), np.zeros(nv - N)][None, :], [1.0], bounds, maximize=maximize)
        if not res.ok:
            raise RuntimeError(f"LP failed: {res.status}")
        return res.x

    def payoffs(self, mu):
        return self.Uf.T @ mu[: self.N]

    def extremes(self):
        hi = np.array([self.payoffs(self.solve(self.Uf[:, i]))[i] for i in range(self.game.n)])
        lo = np.array([self.payoffs(self.solve(self.Uf[:, i], maximize=False))[i] for i in range(self.game.n)])
        return hi, lo

    def lexmax(self, order, tol=1e-9):
        """Maximize u_order[0], then u_order[1] keeping the first, ..."""
        extra_A, extra_b = np.zeros((0, self.N)), np.zeros(0)
        mu = None
        for i in order:
            mu = self.solve(self.Uf[:, i], extra_A=extra_A if len(extra_A) else None,
                            extra_b=extra_b if len(extra_b) else None)
            v = self.payoffs(mu)[i]
            extra_A = np.r_[extra_A, -self.Uf[:, i][None, :]]
            extra_b = np.r_[extra_b, -(v - tol * max(1.0, abs(v)))]
        return mu

    def pareto_gap(self, v):
        """max sum(u - v) over the set subject to u >= v - delta: how much total payoff
        a Pareto improvement on v could add (~0 iff v is Pareto-optimal). delta starts
        tiny and grows only if the LP solver's own feasibility tolerance requires it."""
        scale = max(1.0, float(np.ptp(self.Uf)))
        for delta in (1e-9, 1e-7, 1e-6):
            try:
                mu = self.solve(self.Uf.sum(axis=1), extra_A=-self.Uf.T, extra_b=-(v - delta * scale))
            except RuntimeError:
                continue
            return max(0.0, float(self.payoffs(mu).sum() - v.sum()))
        return float("nan")


def _tradeoff_polytope(game, kind, w, tol):
    P = _Polytope(game, kind)
    hi, lo = P.extremes()
    r = _range(hi, lo)
    act = np.flatnonzero(w > 0)
    # stage 1: min t  s.t.  w_i (hi_i - U_i.mu)/r_i <= t
    A1 = np.c_[-(w[act] / r[act])[:, None] * P.Uf[:, act].T, -np.ones(len(act))]
    b1 = -(w[act] * hi[act] / r[act])
    x = P.solve(np.zeros(P.N), c_t=1.0, extra_A=A1, extra_b=b1, with_t=True, maximize=False)
    t_star = x[-1]
    # stage 2: max sum_i U_i.mu / r_i  s.t. stage-1 constraints with t <= t* + tol
    A2 = np.c_[-(w[act] / r[act])[:, None] * P.Uf[:, act].T]
    b2 = (t_star + tol * max(1.0, abs(t_star))) - w[act] * hi[act] / r[act]
    mu = P.solve(P.Uf @ (1.0 / r), extra_A=A2, extra_b=b2)
    v = P.payoffs(mu)
    mu = mu.reshape(game.shape)
    mu[mu < 1e-12] = 0
    dist = {" , ".join(game.profile_label(p)): float(mu[p]) for p in zip(*np.nonzero(mu))}
    return {"distribution": dist, "payoffs": v, "ideal": hi, "worst": lo,
            "pareto_gap": P.pareto_gap(v)}


# --------------------------------------------------------- finite candidate sets
def _candidates(game: Game, over: str, max_support_size: int = 14):
    """(payoff matrix V (k, n), list of descriptions)."""
    if over == "pure":
        profs = list(np.ndindex(*game.shape))
        return (np.array([game.U[p] for p in profs]),
                [{"profile": list(game.profile_label(p))} for p in profs])
    V, desc = [], []
    for p in pure_nash(game):
        V.append(game.U[p]); desc.append({"profile": list(game.profile_label(p))})
    if game.n == 2 and sum(game.shape) <= max_support_size:
        for x, y in support_enumeration(game):
            if max((x > 1e-9).sum(), (y > 1e-9).sum()) == 1:
                continue                      # pure, already listed
            V.append(game.expected_payoffs([x, y]))
            desc.append({"mixed": {
                game.players[0]: {game.label(0, a): round(float(x[a]), 9) for a in np.flatnonzero(x > 1e-9)},
                game.players[1]: {game.label(1, b): round(float(y[b]), 9) for b in np.flatnonzero(y > 1e-9)}}})
    return np.array(V).reshape(-1, game.n), desc


def _tradeoff_finite(game, over, w, tol):
    V, desc = _candidates(game, over)
    if len(V) == 0:
        raise ValueError(f"no outcomes in set {over!r}")
    hi, lo = V.max(axis=0), V.min(axis=0)
    r = _range(hi, lo)
    mask = _pareto_mask(V)
    idx = np.flatnonzero(mask)
    cheb = np.max(w * (hi - V[idx]) / r, axis=1)
    best = idx[cheb <= cheb.min() + tol]
    k = best[np.argmax((V[best] / r).sum(axis=1))]
    return {**desc[k], "payoffs": V[k], "ideal": hi, "worst": lo, "pareto_gap": 0.0,
            "n_candidates": int(len(V)), "n_pareto": int(mask.sum())}


# ------------------------------------------------------------------ public
def pareto_tradeoff(game: Game, alpha: float = 0.5, players: Sequence[int] = (0, 1),
                    over: Over = "CE", weights: Sequence[float] | None = None,
                    tol: float = 1e-9) -> dict:
    """Pareto-optimal outcome in ``over`` that favors ``players[0]`` by ``alpha``.

    ``weights`` (one per player) overrides ``alpha``/``players`` for n-player
    trade-offs. ``alpha`` is relative to ``over``: do not compare it across sets (see the
    module notes). Returns payoffs, the ideal/worst payoff per player inside the set,
    the chosen outcome (joint distribution, profile or mixed profile), and
    ``pareto_gap`` (how much total payoff a Pareto improvement could add; ~0, and
    ``pareto_verified`` True, when the result is Pareto-optimal within the set up to
    1e-4 of the payoff range; LP round-off on steep frontiers can show up as ~1e-5)."""
    w = _weights(game, alpha, players, weights)
    if over in ("CE", "CCE"):
        out = _tradeoff_polytope(game, over, w, tol)
    elif over in ("nash", "pure"):
        out = _tradeoff_finite(game, over, w, tol)
    else:
        raise ValueError(f"over must be one of CE, CCE, nash, pure; got {over!r}")
    out.update(payoffs=_named(game, out["payoffs"]), ideal=_named(game, out["ideal"]),
               worst=_named(game, out["worst"]), over=over,
               weights={p: float(x) for p, x in zip(game.players, w)},
               pareto_verified=bool(out["pareto_gap"] <= 1e-4 * max(1.0, float(np.ptp(game.U)))))
    if weights is None:
        out["alpha"] = float(alpha)
        out["favors"] = out["favours"] = game.players[players[0]]
    return out


def pareto_frontier(game: Game, players: Sequence[int] = (0, 1), over: Over = "CE",
                    tol: float = 1e-7) -> list[dict]:
    """The Pareto frontier of (u_a, u_b) over the allowed set, as a list of points
    sorted by player a's payoff (ascending).

    CE / CCE: the exact vertices of the frontier (dichotomic search with
    weighted-sum LPs; on a polytope every frontier point is a convex combination
    of consecutive vertices). nash / pure: every non-dominated candidate.
    Other players are ignored here (it is a 2-D projection); use
    ``pareto_tradeoff`` with ``weights`` for n-player trade-offs."""
    a, b = _players(game, players)
    if over in ("nash", "pure"):
        V, desc = _candidates(game, over)
        if len(V) == 0:
            return []
        P2 = V[:, [a, b]]
        mask = _pareto_mask(P2)
        pts = [{**desc[k], "payoffs": _named(game, V[k])} for k in np.flatnonzero(mask)]
        # drop duplicates in (u_a, u_b)
        seen, out = set(), []
        for p in sorted(pts, key=lambda d: (d["payoffs"][game.players[a]], -d["payoffs"][game.players[b]])):
            key = (round(p["payoffs"][game.players[a]], 9), round(p["payoffs"][game.players[b]], 9))
            if key not in seen:
                seen.add(key); out.append(p)
        return out
    if over not in ("CE", "CCE"):
        raise ValueError(f"over must be one of CE, CCE, nash, pure; got {over!r}")

    P = _Polytope(game, over)

    def point(mu):
        v = P.payoffs(mu)
        return np.array([v[a], v[b]]), v

    A2, Av = point(P.lexmax([b, a]))          # best for b  (smallest u_a on frontier)
    B2, Bv = point(P.lexmax([a, b]))          # best for a
    verts = [(A2, Av)]

    def rec(L, R, depth=0):
        lam = np.array([L[1] - R[1], R[0] - L[0]])        # normal to segment L->R
        if depth > 60 or np.all(lam <= tol):
            return
        c = lam[0] * P.Uf[:, a] + lam[1] * P.Uf[:, b]
        C2, Cv = point(P.solve(c))
        scale = max(1.0, abs(lam @ L))
        if lam @ C2 > lam @ L + tol * scale:
            rec(L, C2, depth + 1)
            verts.append((C2, Cv))
            rec(C2, R, depth + 1)

    if np.linalg.norm(B2 - A2) > tol:
        rec(A2, B2)
        verts.append((B2, Bv))
    return [{"payoffs": _named(game, v)} for _, v in verts]
