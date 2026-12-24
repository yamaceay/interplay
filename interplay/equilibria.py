"""Equilibrium concepts built on the same deviation-gain object."""
from __future__ import annotations

import itertools
from typing import Literal, Sequence

import numpy as np

from .deviation import TOL, gains, gains_joint, lp
from .dominance import iterated_elimination
from .game import Game


# ------------------------------------------------------------------ diagnostics
def regrets(game: Game, sigma: Sequence[np.ndarray]) -> np.ndarray:
    """Per-player max gain from a unilateral pure deviation (>= 0)."""
    v = game.expected_payoffs(sigma)
    return np.array([max(0.0, game.deviation_payoffs(i, sigma).max() - v[i]) for i in range(game.n)])


def nash_gap(game: Game, sigma) -> float:
    """max_i regret_i -- 0 exactly at a Nash equilibrium (the eps of an eps-NE)."""
    return float(regrets(game, sigma).max())


def joint_gaps(game: Game, mu: np.ndarray) -> dict:
    """CCE and CE violation of a joint distribution mu (shape game.shape)."""
    cce, ce = 0.0, 0.0
    for i in range(game.n):
        G = gains_joint(game, i)                     # (m_i, *shape)
        cce = max(cce, float(np.tensordot(G, mu, axes=game.n).max()))
        mu_i = np.moveaxis(mu, i, 0).reshape(game.shape[i], -1)   # (a, k)
        D = gains(game, i)                           # (a, b, k)
        ce = max(ce, float(np.einsum("ak,abk->ab", mu_i, D).max()))
    return {"cce_gap": max(cce, 0.0), "ce_gap": max(ce, 0.0)}


# ----------------------------------------------------------------- pure Nash
def pure_nash(game: Game, tol: float = TOL) -> list[tuple[int, ...]]:
    ok = np.ones(game.shape, bool)
    for i in range(game.n):
        Ui = game.U[..., i]
        ok &= Ui >= Ui.max(axis=i, keepdims=True) - tol
    return [tuple(int(x) for x in p) for p in np.argwhere(ok)]


def pure_nash_labels(game: Game) -> list[tuple[str, ...]]:
    return [game.profile_label(p) for p in pure_nash(game)]


# --------------------------------------------------- 2-player support enumeration
def _support_lp(M: np.ndarray, S_own: tuple, S_opp: tuple):
    """Find opponent mix y on S_opp making all own strategies in S_own indifferent
    (value v) and no own strategy outside better. M: own payoffs (m_own, m_opp)."""
    m_own, m_opp = M.shape
    # vars: y (m_opp), v
    A_eq = [np.r_[np.ones(m_opp), 0.0]]; b_eq = [1.0]
    A_ub, b_ub = [], []
    for a in range(m_own):
        row = np.r_[M[a], -1.0]
        if a in S_own:
            A_eq.append(row); b_eq.append(0.0)
        else:
            A_ub.append(row); b_ub.append(0.0)
    bounds = [(0, 1) if j in S_opp else (0, 0) for j in range(m_opp)] + [(None, None)]
    res = lp(np.zeros(m_opp + 1), np.array(A_ub) if A_ub else None, b_ub or None,
             np.array(A_eq), b_eq, bounds)
    return res.x[:m_opp] if res.ok else None


def support_enumeration(game: Game, equal_size_only: bool = False, max_support: int | None = None):
    """All Nash equilibria of a 2-player game found by enumerating support pairs.

    Each support pair is an LP feasibility problem, so degenerate games are
    handled (but a continuum of equilibria is reported only by its vertices that
    happen to be found). Exponential in the number of strategies -- fine up to ~12."""
    if game.n != 2:
        raise ValueError("support enumeration is 2-player only; use dynamics for n > 2")
    A, B = game.U[..., 0], game.U[..., 1]
    m1, m2 = game.shape
    max_support = max_support or max(m1, m2)
    found = []
    for k1 in range(1, min(m1, max_support) + 1):
        for k2 in range(1, min(m2, max_support) + 1):
            if equal_size_only and k1 != k2:
                continue
            for S1 in itertools.combinations(range(m1), k1):
                for S2 in itertools.combinations(range(m2), k2):
                    y = _support_lp(A, S1, S2)
                    if y is None:
                        continue
                    x = _support_lp(B.T, S2, S1)
                    if x is None:
                        continue
                    if nash_gap(game, [x, y]) > 1e-7:
                        continue
                    if not any(np.allclose(x, fx, atol=1e-7) and np.allclose(y, fy, atol=1e-7)
                               for fx, fy in found):
                        found.append((x, y))
    return found


def nash_2p(game: Game, max_support_size: int = 14) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Support enumeration on what strict elimination leaves (which loses no Nash
    equilibrium), lifted back to the full game. None if m1 + m2 is still too large."""
    red = iterated_elimination(game.nominal(), "strict", "mixed").game
    if sum(red.shape) > max_support_size:
        return None
    kept = [np.isin(game.survivors[i], red.survivors[i]) for i in range(2)]
    out = []
    for sigma in support_enumeration(red):
        full = [np.zeros(m) for m in game.shape]
        for i in range(2):
            full[i][kept[i]] = sigma[i]
        out.append(tuple(full))
    return out


# -------------------------------------------------- correlated / coarse correlated
Objective = Literal["welfare", "egalitarian", "feasible"] | Sequence[float]


def ce_polytope(game: Game, kind: Literal["CE", "CCE"] = "CE", eps: float = 0.0):
    """Linear description of the CE / CCE set over joint distributions mu (flattened,
    length N = prod(shape)): ``A_ub @ mu <= b_ub``, ``mu >= 0``, ``sum(mu) = 1``.

    Returns (A_ub, b_ub, N). Each row is one deviation constraint built from the
    deviation-gain tensor (see deviation.py)."""
    if kind not in ("CE", "CCE"):
        raise ValueError(f"kind must be 'CE' or 'CCE', got {kind!r}")
    shape, N = game.shape, int(np.prod(game.shape))
    rows = []
    for i in range(game.n):
        if kind == "CCE":
            rows.extend(gains_joint(game, i).reshape(game.shape[i], N))
            continue
        D = gains(game, i)                     # (a, b, k)
        m_i = shape[i]
        opp_shape = [m for j, m in enumerate(shape) if j != i]
        for a in range(m_i):
            for b in range(m_i):
                if a == b:
                    continue
                T = np.zeros((m_i, D.shape[2]))
                T[a] = D[a, b]
                rows.append(np.moveaxis(T.reshape(m_i, *opp_shape), 0, i).reshape(N))
    A = np.array(rows) if rows else np.zeros((0, N))
    return A, np.full(len(A), eps), N


def correlated_equilibrium(game: Game, kind: Literal["CE", "CCE"] = "CE",
                           objective: Objective = "welfare", eps: float = 0.0,
                           maximize: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
    """LP over joint distributions mu on pure profiles.

    objective: 'welfare' (sum of payoffs), 'egalitarian' (max-min payoff),
    'feasible', or a weight vector over players. Set maximize=False to find the
    *worst* CE (useful for price-of-anarchy style bounds).
    Returns (mu, expected payoffs) or None."""
    shape = game.shape
    A, b, N = ce_polytope(game, kind, eps)
    Uflat = game.U.reshape(N, game.n)

    egal = isinstance(objective, str) and objective == "egalitarian"
    nv = N + (1 if egal else 0)
    A_ub = np.c_[A, np.zeros((len(A), nv - N))]
    b_ub = b
    if egal:   # t <= E[u_i]  <=>  t - Uflat[:, i] . mu <= 0
        A_ub = np.r_[A_ub, np.c_[-Uflat.T, np.ones(game.n)]]
        b_ub = np.r_[b_ub, np.zeros(game.n)]
        c = np.r_[np.zeros(N), 1.0]
    elif isinstance(objective, str) and objective == "feasible":
        c = np.zeros(N)
    else:
        if isinstance(objective, str) and objective != "welfare":
            raise ValueError(f"unknown objective {objective!r}")
        w = np.ones(game.n) if isinstance(objective, str) else np.asarray(objective, float)
        if w.shape != (game.n,):
            raise ValueError(f"weight vector needs {game.n} entries, got {w.shape}")
        c = Uflat @ w
    bounds = [(0, 1)] * N + ([(None, None)] if egal else [])
    res = lp(c, A_ub, b_ub, np.r_[np.ones(N), np.zeros(nv - N)][None, :], [1.0], bounds,
             maximize=maximize)
    if not res.ok:
        return None
    mu = res.x[:N].reshape(shape)
    mu[mu < 1e-12] = 0
    return mu, game.joint_expected(mu)


# ----------------------------------------------------------- security / zero-sum
def maxmin(game: Game, i: int) -> tuple[np.ndarray, float]:
    """Player i's security (maxmin) mixed strategy against *correlated* opponents."""
    M = game.payoff_matrix(i)
    m, K = M.shape
    res = lp(np.r_[np.zeros(m), 1.0], np.c_[-M.T, np.ones(K)], np.zeros(K),
             np.r_[np.ones(m), 0.0][None, :], [1.0], [(0, 1)] * m + [(None, None)], maximize=True)
    return res.x[:m], res.value + 0.0


def is_constant_sum(game: Game, tol=1e-9) -> bool:
    s = game.U.sum(axis=-1)
    return bool(np.ptp(s) < tol)


# --------------------------------------------------------------------- Pareto
def pareto_pure(game: Game) -> list[tuple[int, ...]]:
    profs = list(np.ndindex(*game.shape))
    V = np.array([game.U[p] for p in profs])
    out = []
    for a, p in enumerate(profs):
        dominated = np.any(np.all(V >= V[a], axis=1) & np.any(V > V[a], axis=1))
        if not dominated:
            out.append(p)
    return out


# ------------------------------------------------------------------ Stackelberg
def stackelberg(game: Game, leader: int = 0) -> dict:
    """Optimal mixed commitment for the leader in a 2-player game (follower breaks
    ties in the leader's favour) -- one LP per follower action (Conitzer & Sandholm 2006)."""
    if game.n != 2:
        raise ValueError("2-player only")
    f = 1 - leader
    L = np.moveaxis(game.U[..., leader], leader, 0)     # (m_L, m_F)
    F = np.moveaxis(game.U[..., f], leader, 0)          # (m_L, m_F)
    mL, mF = L.shape
    best = None
    for j in range(mF):
        # max x.L[:, j]  s.t.  x.F[:, j] >= x.F[:, j'] for all j'
        A_ub = np.array([F[:, jj] - F[:, j] for jj in range(mF) if jj != j]) if mF > 1 else None
        res = lp(L[:, j], A_ub, np.zeros(mF - 1) if mF > 1 else None,
                 np.ones((1, mL)), [1.0], [(0, 1)] * mL, maximize=True)
        if res.ok and (best is None or res.value > best[2]):
            best = (res.x, j, res.value)
    x, j, v = best
    return {"leader": game.players[leader],
            "commitment": {game.label(leader, a): float(x[a]) for a in np.flatnonzero(x > 1e-9)},
            "follower_response": game.label(f, j),
            "leader_value": v + 0.0, "follower_value": float(x @ F[:, j])}
