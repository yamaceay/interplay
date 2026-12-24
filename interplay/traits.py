"""Traits: players who care, positively or negatively, about each other's payoffs.

Player i does not maximise the given ("material") payoff u_i but

    v_i(s) = u_i(s) + sum_{j != i} theta_ij(s) * u_j(s).

theta_ij > 0 is cooperative towards j, 0 selfish, < 0 spiteful. With every theta = 1
all players maximise total payoff; with theta = -1 a 2-player game becomes zero-sum.

The trait may depend on the situation through ``rules``: "Row is generous, except when
Col defects" is theta 0.8 plus the rule {"player": "Row", "when": {"Col": "Defect"},
"theta": 0}. A rule looks at the outcome being valued, not at beliefs or intentions.

Players may also dislike unequal outcomes (Fehr and Schmidt, 1999):

    v_i -= envy_i * (average amount by which others are ahead of i)
         + guilt_i * (average amount by which i is ahead of others)

Kindness and guilt differ: a kind player gives to anybody, a guilty one only to those who
have less. So kindness can make cooperation the only outcome, while guilt usually makes it
possible but leaves mutual defection stable too, because nobody is ahead there. Fehr and
Schmidt assume 0 <= guilt < 1 and guilt <= envy. Guilt of 1 or more is allowed but odd: such
a player would throw away a lead rather than keep it, and results carry a ``note`` about it.

``with_traits`` returns an ordinary Game, so every solver applies to it. Behaviour comes
from v; what players actually receive is still u, so results report both.

theta adds one player's payoffs to another's. It therefore needs cardinal payoffs in
comparable units: rescaling one player's payoffs changes what theta means. Envy and guilt
compare levels, so for them the zero points must be comparable as well.
"""
from __future__ import annotations

import warnings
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


def _per_player(game: Game, x: Any, what: str) -> np.ndarray:
    try:
        a = np.asarray(x, float)
    except (TypeError, ValueError):
        a = np.array(np.nan)
    if a.shape not in ((), (game.n,)) or not np.isfinite(a).all():
        raise ValueError(f"{what} must be a finite number or {game.n} numbers (one per player)")
    return np.broadcast_to(a, (game.n,)).copy()


def _guilt_note(game: Game, guilt) -> str | None:
    who = [p for p, g in zip(game.players, np.broadcast_to(guilt, (game.n,))) if g >= 1]
    return (f"guilt of 1 or more ({', '.join(who)}): such players would rather destroy their own lead "
            "than keep it; realistic values are below 1") if who else None


def _inequality(U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(how far the others are ahead of i, how far i is ahead of them), averaged over them."""
    lead = U[..., :, None] - U[..., None, :]                    # [..., i, j] = u_i - u_j
    others = max(U.shape[-1] - 1, 1)
    return np.maximum(-lead, 0).sum(-1) / others, np.maximum(lead, 0).sum(-1) / others


# ------------------------------------------------------------- transformation
def with_traits(game: Game, theta: Theta = 0.0, rules: Sequence[dict] | None = None,
                envy: float | Sequence[float] = 0.0, guilt: float | Sequence[float] = 0.0) -> Game:
    """The game players actually play when they value outcomes by v.

    ``theta``: one number, one per player, or a matrix theta[i][j] (i's concern for j; the
    diagonal is ignored). ``rules``: dicts with ``player``, ``theta``, and optionally
    ``toward`` (default: everyone else) and ``when`` ({player: strategy}, default: always).
    Later rules win and concern theta only. ``envy`` / ``guilt``: dislike of being behind /
    ahead, one number or one per player; guilt of 1 or more gives a warning. Interval payoffs
    become the exact range of v."""
    note = _guilt_note(game, _per_player(game, guilt, "guilt"))
    if note:
        warnings.warn(note, stacklevel=2)
    return _felt(game, theta, rules, envy, guilt)


def _felt(game: Game, theta, rules, envy, guilt) -> Game:
    T, _ = _theta_tensor(game, theta, rules)
    envy, guilt = _per_player(game, envy, "envy"), _per_player(game, guilt, "guilt")
    behind, ahead = _inequality(game.U)
    V = game.U + np.einsum("...ij,...j->...i", T, game.U) - envy * behind - guilt * ahead

    lo = hi = None
    if game.has_intervals:
        lo, hi = _bounds(game, T, envy, guilt)
    return Game(V, list(game.players), [list(s) for s in game.strategies],
                [s.copy() for s in game.survivors], U_low=lo, U_high=hi)


def _bounds(game: Game, T, envy, guilt) -> tuple[np.ndarray, np.ndarray]:
    """Exact range of v over the payoff intervals. For a fixed u_i the others' terms separate,
    and each is linear in u_j except for a kink at u_j = u_i. As u_i moves, kinks appear only at
    the others' bounds. So trying those points for u_i, and for u_j its bounds and u_i, is enough."""
    L, H, n = game.U_low, game.U_high, game.n
    lo, hi = np.empty_like(L), np.empty_like(H)
    for i in range(n):
        points = np.stack([np.clip(X[..., j], L[..., i], H[..., i]) for X in (L, H) for j in range(n)])
        low, high = points.copy(), points.copy()                 # one row per candidate u_i
        for j in range(n):
            if j == i:
                continue
            choices = np.stack([np.broadcast_to(L[..., j], points.shape), np.broadcast_to(H[..., j], points.shape),
                                np.clip(points, L[..., j], H[..., j])])
            term = (T[..., i, j] * choices - envy[i] / (n - 1) * np.maximum(choices - points, 0)
                    - guilt[i] / (n - 1) * np.maximum(points - choices, 0))
            low, high = low + term.min(axis=0), high + term.max(axis=0)
        lo[..., i], hi[..., i] = low.min(axis=0), high.max(axis=0)
    return lo, hi


def _named(game: Game, v) -> dict[str, float]:
    return {p: float(x) + 0.0 for p, x in zip(game.players, v)}


def trait_equilibria(game: Game, theta: Theta = 0.0, rules: Sequence[dict] | None = None,
                     max_support_size: int = 14, envy: float | Sequence[float] = 0.0,
                     guilt: float | Sequence[float] = 0.0) -> dict:
    """Nash equilibria of the trait-adjusted game, each with the material ``payoffs``
    players receive and the ``adjusted_payoffs`` they act on. Mixed equilibria are
    included for 2-player games small enough after strict elimination; otherwise
    ``mixed_note`` says why they are missing."""
    adj = _felt(game, theta, rules, envy, guilt)
    out: dict = {"pure_nash": [{"profile": list(game.profile_label(p)), "payoffs": _named(game, game.U[p]),
                                "adjusted_payoffs": _named(game, adj.U[p])} for p in pure_nash(adj)]}
    note = _guilt_note(game, guilt)
    if note:
        out["note"] = note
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


def trait_sweep(game: Game, low: float | None = None, high: float = 1.0, theta: Theta = 0.0,
                vary: Sequence[str | int] | None = None, toward: Sequence[str | int] | None = None,
                rules: Sequence[dict] | None = None, envy: float | Sequence[float] = 0.0,
                guilt: float | Sequence[float] = 0.0, what: str = "theta") -> dict:
    """How the prediction changes as a trait moves from ``low`` to ``high``.

    ``what`` moves: "theta" (from -1 unless ``low`` is given), "envy" or "guilt" (from 0).
    The moving value t replaces that trait for every player in ``vary`` (default: all) and,
    for theta, towards every player in ``toward`` (default: all). Everything else stays at
    ``theta``, ``envy`` and ``guilt``, and ``rules`` always win for theta.

    v is linear in t, so each pure profile is an equilibrium on one interval of t, found
    exactly rather than on a grid. Returns those ``equilibria`` intervals, the intervals on
    which a strategy is strictly ``dominant``, the ``thresholds`` where either changes, and
    the ``segments`` between thresholds. Mixed equilibria are not tracked; use
    ``trait_equilibria`` at a given theta."""
    if what not in ("theta", "envy", "guilt"):
        raise ValueError(f"what must be theta, envy or guilt, got {what!r}")
    if what != "theta" and toward is not None:
        raise ValueError("'toward' is only for theta: envy and guilt compare with everybody")
    low = (-1.0 if what == "theta" else 0.0) if low is None else low
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"need finite low < high, got {low}, {high}")
    n = game.n
    I = range(n) if vary is None else [_index(game.players, p, "player") for p in vary]
    J = range(n) if toward is None else [_index(game.players, p, "player") for p in toward]
    T, fixed = _theta_tensor(game, theta, rules)
    level = {"envy": _per_player(game, envy, "envy"), "guilt": _per_player(game, guilt, "guilt")}
    unequal = dict(zip(("envy", "guilt"), _inequality(game.U)))
    moving = np.zeros((n, n), bool)
    moving[np.ix_(list(I), list(J))] = True
    np.fill_diagonal(moving, False)
    if not moving.any():
        raise ValueError("nothing to vary: 'vary' and 'toward' name no pair of different players")
    top = level["guilt"].copy()
    if what == "guilt":
        top[moving.any(axis=1)] = np.nextafter(high, low)            # high = 1 itself is only the end of the range
    note = _guilt_note(game, top)
    # v(t) = B + t * C
    if what == "theta":
        M = moving & ~fixed
        rest, slope = np.where(M, 0.0, T), np.einsum("...ij,...j->...i", M.astype(float), game.U)
    else:
        chosen = moving.any(axis=1)
        level[what][chosen] = 0.0
        rest, slope = T, np.where(chosen, -unequal[what], 0.0)
    B = Game(game.U + np.einsum("...ij,...j->...i", rest, game.U) - sum(level[k] * unequal[k] for k in level))
    C = Game(slope)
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
    return {"what": what, "low": float(low), "high": float(high), "thresholds": thresholds,
            "segments": segments, "equilibria": equilibria, "dominant": dominant,
            **({"note": note} if note else {})}
