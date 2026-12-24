"""Traits: players who care, positively or negatively, about each other's payoffs.

Player i does not maximise the given ("material") payoff u_i but

    v_i(s) = u_i(s) + sum_{j != i} theta_ij(s) * u_j(s).

theta_ij > 0 is cooperative towards j, 0 selfish, < 0 spiteful. With every theta = 1
all players maximise total payoff; with theta = -1 a 2-player game becomes zero-sum.

The trait may depend on the situation through ``rules``: "Row is generous, except when
Col defects" is theta 0.8 plus the rule {"player": "Row", "when": {"Col": "Defect"},
"theta": 0}. A rule looks at the outcome being valued, not at beliefs or intentions.

``with_traits`` returns an ordinary Game, so every solver applies to it. Behaviour comes
from v; what players actually receive is still u, so results report both.

theta adds one player's payoffs to another's. It therefore needs cardinal payoffs in
comparable units: rescaling one player's payoffs changes what theta means.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .deviation import gains, gains_joint
from .equilibria import nash_2p, nash_gap, pure_nash
from .game import Game

Theta = float | Sequence[float] | Sequence[Sequence[float]]
_RULE_KEYS = {"player", "toward", "when", "theta"}


# ------------------------------------------------------------------- inputs
def _index(names: Sequence[str], ref: Any, what: str) -> int:
    if isinstance(ref, str) and ref in names:
        return list(names).index(ref)
    if isinstance(ref, (int, np.integer)) and not isinstance(ref, bool) and 0 <= ref < len(names):
        return int(ref)
    raise ValueError(f"unknown {what} {ref!r}; expected one of {list(names)} or an index")


def _theta_matrix(game: Game, theta: Theta) -> np.ndarray:
    """One number (everyone), one per player (towards all others), or theta[i][j]."""
    n = game.n
    try:
        T = np.asarray(theta, float)
    except (TypeError, ValueError):
        T = np.array(np.nan)
    if T.shape == (n,):
        T = T[:, None]
    if T.shape not in ((), (n, 1), (n, n)) or not np.isfinite(T).all():
        raise ValueError(f"theta must be a finite number, {n} numbers (one per player) or a {n}x{n} matrix")
    T = np.broadcast_to(T, (n, n)).copy()
    np.fill_diagonal(T, 0.0)
    return T


def _theta_tensor(game: Game, theta: Theta, rules: Sequence[dict] | None):
    """(theta_ij at every profile, shape (*shape, n, n); mask of entries set by a rule)."""
    T = np.broadcast_to(_theta_matrix(game, theta), (*game.shape, game.n, game.n)).copy()
    fixed = np.zeros(T.shape, bool)
    for k, rule in enumerate(rules or ()):
        where = f"rules[{k}]"
        if not isinstance(rule, dict) or not {"player", "theta"} <= set(rule) <= _RULE_KEYS:
            raise ValueError(f"{where} needs 'player' and 'theta', optionally 'toward' and 'when'")
        value = rule["theta"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{where}: theta must be a finite number, got {value!r}")
        when = rule.get("when") or {}
        if not isinstance(when, dict):
            raise ValueError(f"{where}: 'when' must map players to strategies")
        i = _index(game.players, rule["player"], "player")
        toward = rule.get("toward")
        if toward is None:
            js = [j for j in range(game.n) if j != i]
        else:
            js = [_index(game.players, toward, "player")]
            if js == [i]:
                raise ValueError(f"{where}: 'player' and 'toward' must differ")
        at: list = [slice(None)] * game.n
        for who, strategy in when.items():
            p = _index(game.players, who, "player")
            at[p] = _index(game.strategies[p], strategy, f"strategy of {game.players[p]}")
        for j in js:
            T[(*at, i, j)] = value
            fixed[(*at, i, j)] = True
    return T, fixed


# ------------------------------------------------------------- transformation
def with_traits(game: Game, theta: Theta = 0.0, rules: Sequence[dict] | None = None) -> Game:
    """The game players actually play when they value outcomes by v.

    ``theta``: one number, one per player, or a matrix theta[i][j] (i's concern for j; the
    diagonal is ignored). ``rules``: dicts with ``player``, ``theta``, and optionally
    ``toward`` (default: everyone else) and ``when`` ({player: strategy}, default: always).
    Later rules win. Interval payoffs stay intervals that contain every possible value of v."""
    T, _ = _theta_tensor(game, theta, rules)

    def mix(own, other):
        return own + np.einsum("...ij,...j->...i", T, other)

    lo = hi = None
    if game.has_intervals:
        pos, neg = np.maximum(T, 0), np.minimum(T, 0)
        up = lambda A, B: np.einsum("...ij,...j->...i", A, B)
        lo = game.U_low + up(pos, game.U_low) + up(neg, game.U_high)
        hi = game.U_high + up(pos, game.U_high) + up(neg, game.U_low)
    return Game(mix(game.U, game.U), list(game.players), [list(s) for s in game.strategies],
                [s.copy() for s in game.survivors], U_low=lo, U_high=hi)


def _named(game: Game, v) -> dict[str, float]:
    return {p: float(x) + 0.0 for p, x in zip(game.players, v)}


def trait_equilibria(game: Game, theta: Theta = 0.0, rules: Sequence[dict] | None = None,
                     max_support_size: int = 14) -> dict:
    """Nash equilibria of the trait-adjusted game, each with the material ``payoffs``
    players receive and the ``adjusted_payoffs`` they act on. Mixed equilibria are
    included for 2-player games small enough after strict elimination; otherwise
    ``mixed_note`` says why they are missing."""
    adj = with_traits(game, theta, rules)
    out: dict = {"pure_nash": [{"profile": list(game.profile_label(p)), "payoffs": _named(game, game.U[p]),
                                "adjusted_payoffs": _named(game, adj.U[p])} for p in pure_nash(adj)]}
    eqs = nash_2p(adj, max_support_size) if game.n == 2 else None
    if eqs is None:
        out["mixed_note"] = ("mixed equilibria are only computed for 2 players" if game.n != 2 else
                             f"too large for support enumeration (limit m1+m2 <= {max_support_size})")
        return out
    out["mixed_nash"] = [
        {"strategies": {game.players[i]: {game.label(i, s): float(x[s]) for s in np.flatnonzero(x > 1e-9)}
                        for i, x in enumerate(sigma)},
         "payoffs": _named(game, game.expected_payoffs(sigma)),
         "adjusted_payoffs": _named(game, adj.expected_payoffs(sigma)),
         "nash_gap": nash_gap(adj, sigma)}
        for sigma in eqs if max((x > 1e-9).sum() for x in sigma) > 1]
    return out


# --------------------------------------------------------------------- sweep
def _interval(c0: np.ndarray, c1: np.ndarray, lo: float, hi: float, tol: float, strict: bool):
    """The t in [lo, hi] with c0 + t * c1 <= 0 (or < 0) in every entry, or None."""
    flat = np.abs(c1) <= tol
    if np.any(c0[flat] >= -tol) if strict else np.any(c0[flat] > tol):
        return None
    root = -c0[~flat] / c1[~flat]
    rising = c1[~flat] > 0
    lo = max(lo, root[~rising].max(initial=-np.inf))
    hi = min(hi, root[rising].min(initial=np.inf))
    if hi - lo < (1e-9 if strict else -1e-9):
        return None
    return float(lo) + 0.0, float(max(lo, hi)) + 0.0


def _segments(entries: list[dict], low: float, high: float):
    """Split [low, high] wherever an entry's from/to interval starts or ends:
    (thresholds, [(from, to, entries that hold in between)])."""
    cuts = [low]
    for x in sorted(e[k] for e in entries for k in ("from", "to")):
        if x > cuts[-1] + 1e-9 and x < high - 1e-9:
            cuts.append(x)
    cuts = [float(x) for x in cuts + [high]]
    return cuts[1:-1], [(a, b, [e for e in entries if e["from"] <= (a + b) / 2 <= e["to"]])
                        for a, b in zip(cuts, cuts[1:])]


def trait_sweep(game: Game, low: float = -1.0, high: float = 1.0, theta: Theta = 0.0,
                vary: Sequence[str | int] | None = None, toward: Sequence[str | int] | None = None,
                rules: Sequence[dict] | None = None) -> dict:
    """How the prediction changes as a trait moves from ``low`` to ``high``.

    The moving value t replaces theta_ij for every i in ``vary`` and j in ``toward``
    (default: all players). Other entries stay at ``theta``, and ``rules`` always win.

    v is linear in t, so each pure profile is an equilibrium on one interval of t, found
    exactly rather than on a grid. Returns those ``equilibria`` intervals, the intervals on
    which a strategy is strictly ``dominant``, the ``thresholds`` where either changes, and
    the ``segments`` between thresholds. Mixed equilibria are not tracked; use
    ``trait_equilibria`` at a given theta."""
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"need finite low < high, got {low}, {high}")
    n = game.n
    I = range(n) if vary is None else [_index(game.players, p, "player") for p in vary]
    J = range(n) if toward is None else [_index(game.players, p, "player") for p in toward]
    T, fixed = _theta_tensor(game, theta, rules)
    moving = np.zeros((n, n), bool)
    moving[np.ix_(list(I), list(J))] = True
    np.fill_diagonal(moving, False)
    if not moving.any():
        raise ValueError("nothing to vary: 'vary' and 'toward' name no pair of different players")
    M = moving & ~fixed
    # v(t) = B + t * C
    B = Game(game.U + np.einsum("...ij,...j->...i", np.where(M, 0.0, T), game.U))
    C = Game(np.einsum("...ij,...j->...i", M.astype(float), game.U))
    tol = 1e-9 * max(1.0, float(np.abs(B.U).max()), float(np.abs(C.U).max()))

    g0 = np.concatenate([gains_joint(B, i) for i in range(n)])      # (all deviations, *shape)
    g1 = np.concatenate([gains_joint(C, i) for i in range(n)])
    equilibria = []
    for p in np.ndindex(*game.shape):
        iv = _interval(g0[(slice(None), *p)], g1[(slice(None), *p)], low, high, tol, strict=False)
        if iv:
            equilibria.append({"profile": list(game.profile_label(p)), "from": iv[0], "to": iv[1],
                               "payoffs": _named(game, game.U[p])})
    dominant = []
    for i in range(n):
        if game.shape[i] < 2:
            continue
        d0, d1 = gains(B, i), gains(C, i)                           # (a, b, k)
        for a in range(game.shape[i]):
            others = np.arange(game.shape[i]) != a
            iv = _interval(d0[a, others].ravel(), d1[a, others].ravel(), low, high, tol, strict=True)
            if iv:
                dominant.append({"player": game.players[i], "strategy": game.label(i, a),
                                 "from": iv[0], "to": iv[1]})

    thresholds, segments = _segments(equilibria + dominant, low, high)
    segments = [{"from": a, "to": b, "pure_nash": [e["profile"] for e in inside if "profile" in e],
                 "dominant": {e["player"]: e["strategy"] for e in inside if "strategy" in e}}
                for a, b, inside in segments]
    return {"low": float(low), "high": float(high), "thresholds": thresholds,
            "segments": segments, "equilibria": equilibria, "dominant": dominant}
