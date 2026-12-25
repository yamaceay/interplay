"""Bargaining solutions: divide the gains over a disagreement point.

Where ``tradeoff`` measures distance from each player's *best* outcome, bargaining
measures gains over what each player gets if talks fail, the disagreement point d
(by default the maxmin values). With S_d = {u in S : u >= d} and weights w:

  * ``nash``: maximize prod_i (u_i - d_i)^w_i. Rescaling a player's payoffs, or
    removing outcomes that were not chosen, does not change the answer; w is the
    bargaining power.
  * ``kalai_smorodinsky``: gains proportional to w_i * (ideal_i - d_i), where
    ideal_i is player i's best payoff in S_d.
  * ``egalitarian``: gains proportional to w_i. Compares payoffs across players,
    so it does depend on their scales.

The set S (``over``) is convex: ``"CE"``, ``"CCE"``, or ``"hull"``, every lottery over
pure profiles (binding agreements, no incentive constraints). With the maxmin
disagreement point S_d is never empty, since every CCE gives each player at
least their maxmin value.

Two conventions make every answer Pareto-optimal, not just weakly so:
players who cannot gain over d anywhere in S_d are left out of the rule, and any
payoff still available afterward is handed out by a final LP that lowers nobody.
That LP can break exact proportionality for the last two rules.
"""
from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from scipy.optimize import minimize

from .equilibria import maxmin
from .game import Game
from .tradeoff import _named, _Polytope, _weights

Rule = Literal["nash", "kalai_smorodinsky", "egalitarian"]
ConvexSet = Literal["CE", "CCE", "hull"]
RULES = ("nash", "kalai_smorodinsky", "egalitarian")
SETS = ("CE", "CCE", "hull")
_GAP_TOL = 1e-7


class _Feasible:
    """S_d = {mu in S : E_mu u >= d}, with just enough slack for the LP solver."""

    def __init__(self, P: _Polytope, d: np.ndarray, scale: float):
        self.P, self.d = P, d
        for slack in (0.0, 1e-9, 1e-7, 1e-6):
            self.floor = d - slack * scale
            try:
                self.best = [self.solve(P.Uf[:, i]) for i in range(P.game.n)]
                return
            except RuntimeError:
                continue
        raise ValueError("no allowed outcome gives every player at least the disagreement "
                         f"payoffs {_named(P.game, d)}")

    def solve(self, c, floor=None):
        floor = self.floor if floor is None else floor
        return self.P.solve(c, extra_A=-self.P.Uf.T, extra_b=-floor)


def _mix(G: np.ndarray, w: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Maximize w . log(lam @ G) over the simplex. SLSQP gets close; its stopping rule
    ignores players with tiny weights, so finish with exact line searches that move
    probability from the worst outcome in use to the best one."""
    res = minimize(lambda l: -w @ np.log(np.maximum(l @ G, 1e-12)), lam,
                   jac=lambda l: -G @ (w / np.maximum(l @ G, 1e-12)),
                   bounds=[(0, 1)] * len(lam), method="SLSQP",
                   constraints={"type": "eq", "fun": lambda l: l.sum() - 1,
                                "jac": lambda l: np.ones_like(l)},
                   options={"ftol": 1e-15, "maxiter": 500})
    lam = np.clip(res.x, 0, None) if np.isfinite(res.x).all() else lam
    lam = lam / lam.sum()
    for _ in range(500):
        g = np.maximum(lam @ G, 1e-12)
        slope = G @ (w / g)                             # = 1 on every outcome in use at the optimum
        up = int(slope.argmax())
        down = int(np.where(lam > 0, slope, np.inf).argmin())
        if slope[up] - 1.0 <= _GAP_TOL / 100:
            break
        dg = G[up] - G[down]
        lo, hi = 0.0, float(lam[down])
        if w @ (dg / np.maximum(g + hi * dg, 1e-12)) < 0:
            for _ in range(60):                         # bisect the decreasing derivative
                mid = (lo + hi) / 2
                if w @ (dg / np.maximum(g + mid * dg, 1e-12)) > 0:
                    lo = mid
                else:
                    hi = mid
        lam[up] += hi
        lam[down] = max(0.0, lam[down] - hi)
    return lam


def _nash(F: _Feasible, w: np.ndarray, act: np.ndarray, span: np.ndarray):
    """Maximize sum_i w_i log(gain_i) by simplicial decomposition.

    Keep a few outcomes, solve the small smooth problem over their mixtures, then
    ask one LP for the outcome that most improves on it. That LP is also the
    certificate: by concavity, max_u sum_i w_i gain_i(u)/gain_i(v) - sum_i w_i bounds how
    far the log-objective at v is from the optimum."""
    P, w = F.P, w[act] / w[act].sum()

    def gain(mu):
        return (P.payoffs(mu)[act] - F.d[act]) / span[act]

    mus = [F.best[i] for i in act]
    G = np.array([gain(m) for m in mus])
    lam = np.full(len(mus), 1.0 / len(mus))
    best = (np.inf, None)
    for _ in range(100):
        if len(mus) > 1:
            lam = _mix(G, w, lam)
        g = np.maximum(lam @ G, 1e-12)
        new = F.solve(P.Uf[:, act] @ (w / g / span[act]))
        gap = max(0.0, float(w @ (gain(new) / g)) - 1.0)
        if gap < best[0]:
            best = (gap, lam @ np.array(mus))
        if gap <= _GAP_TOL:
            break
        if np.any(np.all(np.abs(G - gain(new)) < 1e-10, axis=1)):
            break                                       # nothing new to add
        mus.append(new)
        G = np.r_[G, gain(new)[None, :]]
        lam = np.r_[0.9 * lam, 0.1]
    return best[1], best[0]


def _proportional(F: _Feasible, direction: np.ndarray, act: np.ndarray):
    """Largest t with u_i >= d_i + t * direction_i for active players, u >= d for all."""
    P = F.P
    A = np.c_[-P.Uf.T, np.zeros(P.game.n)]
    A[act, -1] = direction[act]
    x = P.solve(np.zeros(P.N), c_t=1.0, extra_A=A, extra_b=-F.floor, with_t=True)
    return x[:-1]


def bargaining_solution(game: Game, rule: Rule = "nash", alpha: float = 0.5,
                        players: Sequence[int] = (0, 1), over: ConvexSet = "CE",
                        weights: Sequence[float] | None = None,
                        disagreement: Sequence[float] | None = None) -> dict:
    """Bargaining solution over a convex set of outcomes.

    ``alpha`` is the bargaining power of ``players[0]`` against ``players[1]`` (0.5 =
    the symmetric solution); in games with more players the others get weight 0,
    so pass ``weights`` (one per player) to include them. ``disagreement`` is one
    payoff per player, default the maxmin values.

    Returns the joint ``distribution``, ``payoffs``, ``gains`` over the disagreement
    point, ``ideal`` payoffs in S_d, and ``pareto_gap`` / ``pareto_verified`` as in
    ``pareto_tradeoff``. For ``rule="nash"``, ``optimality_gap`` bounds how far the
    weighted log of the gains is from its maximum (0 = exactly optimal)."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {', '.join(RULES)}; got {rule!r}")
    if over not in SETS:
        raise ValueError(f"over must be one of {', '.join(SETS)}; got {over!r}")
    w = _weights(game, alpha, players, weights)
    if disagreement is None:
        d = np.array([maxmin(game, i)[1] for i in range(game.n)])
    else:
        d = np.asarray(disagreement, float)
        if d.shape != (game.n,) or not np.isfinite(d).all():
            raise ValueError(f"disagreement must be {game.n} finite numbers")

    P = _Polytope(game, over)
    scale = float(np.ptp(game.U)) or 1.0
    F = _Feasible(P, d, scale)
    ideal = np.array([P.payoffs(m)[i] for i, m in enumerate(F.best)])
    span = ideal - d
    can_gain = span > 1e-6 * scale
    span = np.where(can_gain, span, 1.0)
    act = np.flatnonzero(can_gain & (w > 0))

    mu, gap = None, 0.0
    if len(act) and rule == "nash":
        mu, gap = _nash(F, w, act, span)
    elif len(act):
        mu = _proportional(F, w * span if rule == "kalai_smorodinsky" else w, act)
    # A Nash solution with every possible gainer weighted is already Pareto-optimal.
    if mu is None or rule != "nash" or np.any(can_gain & (w == 0)):
        floor = F.floor if mu is None else np.maximum(F.floor, P.payoffs(mu) - 1e-9 * scale)
        mu = F.solve(P.Uf @ (1.0 / span), floor)

    v = P.payoffs(mu)
    pareto_gap = P.pareto_gap(v)
    joint = mu.reshape(game.shape)
    out = {"rule": rule, "over": over,
           "distribution": {" , ".join(game.profile_label(p)): float(joint[p])
                            for p in zip(*np.nonzero(joint > 1e-12))},
           "payoffs": _named(game, v), "disagreement": _named(game, d),
           "gains": _named(game, v - d), "ideal": _named(game, ideal),
           "weights": _named(game, w), "pareto_gap": pareto_gap,
           "pareto_verified": bool(pareto_gap <= 1e-4 * max(1.0, scale))}
    if rule == "nash":
        out["optimality_gap"] = gap
    if weights is None:
        out["alpha"] = float(alpha)
        out["favors"] = out["favours"] = game.players[players[0]]
    return out
