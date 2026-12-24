"""Bayesian games: players who do not know each other's type.

Each player i privately learns a type t_i, drawn with the others' from a common prior
p(t), and picks an action that may depend on it. A strategy is therefore a plan, one
action (or mix) per type. In a Bayes-Nash equilibrium every type of every player does
as well as possible against the others' plans, given its belief p(t_-i | t_i).

The main use here is unknown traits (``unknown_traits``): the type fixes how much a
player cares about the others (see traits.py), and the others only know the odds.
``BayesianGame`` itself allows any type-dependent payoffs and correlated types.

``normal_form`` is the Harsanyi transformation: an ordinary Game whose strategies are the
plans, so every existing solver applies. Its pure Nash equilibria are exactly the pure
Bayes-Nash equilibria, because every type has positive probability.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .deviation import lp
from .game import Game
from .traits import _felt, _guilt_note, _index, _interval, _named, _segments

MAX_PLAN_PROFILES = 20_000
MAX_SUPPORT_PAIRS = 2_500
MAX_PAYOFFS = 5_000_000


@dataclass
class BayesianGame:
    """U has shape (T_1..T_n, m_1..m_n, n): payoffs by type profile, then action profile.
    ``material`` (same shape) optionally holds what players receive, when that differs
    from the U they act on. ``U_low`` / ``U_high`` (same shape) optionally bound U."""
    U: np.ndarray
    prior: np.ndarray
    players: list[str]
    types: list[list[str]]
    strategies: list[list[str]]
    material: np.ndarray | None = None
    U_low: np.ndarray | None = None
    U_high: np.ndarray | None = None
    note: str | None = None

    def __post_init__(self):
        self.U, self.prior = np.asarray(self.U, float), np.asarray(self.prior, float)
        self.material = self.U if self.material is None else np.asarray(self.material, float)
        T, m = tuple(map(len, self.types)), tuple(map(len, self.strategies))
        if len(T) != self.n or len(m) != self.n or self.U.shape != (*T, *m, self.n) \
                or self.material.shape != self.U.shape:
            raise ValueError(f"payoffs must have shape {(*T, *m, self.n)}, got {self.U.shape}")
        if not np.isfinite(self.U).all() or not np.isfinite(self.material).all():
            raise ValueError("payoffs must be finite")
        if (self.U_low is None) != (self.U_high is None):
            raise ValueError("give both U_low and U_high, or neither")
        if self.U_low is not None:
            self.U_low, self.U_high = np.asarray(self.U_low, float), np.asarray(self.U_high, float)
            if self.U_low.shape != self.U.shape or self.U_high.shape != self.U.shape \
                    or not np.all((self.U_low <= self.U + 1e-9) & (self.U <= self.U_high + 1e-9)):
                raise ValueError("U_low <= U <= U_high must hold everywhere, in the same shape")
        for i, names in enumerate(self.types):
            if len(set(names)) != len(names):
                raise ValueError(f"type names of {self.players[i]} must be unique, got {names}")
        if self.prior.shape != T:
            raise ValueError(f"prior must have shape {T}, got {self.prior.shape}")
        if not np.all(self.prior >= 0) or not abs(self.prior.sum() - 1) < 1e-6:
            raise ValueError("prior must be non-negative and sum to 1")
        self.prior = self.prior / self.prior.sum()
        for i in range(self.n):
            for name, q in zip(self.types[i], self.marginal(i)):
                if q <= 0:
                    raise ValueError(f"type {name!r} of {self.players[i]} has probability 0; remove it")

    @property
    def n(self) -> int:
        return len(self.players)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.U.shape[self.n:-1]

    def marginal(self, i: int) -> np.ndarray:
        return self.prior.sum(axis=tuple(j for j in range(self.n) if j != i))


# ------------------------------------------------------------ building the game
_TYPE_KEYS = {"name", "theta", "prob", "rules", "envy", "guilt"}


def unknown_traits(game: Game, types: Sequence, prior: Any = None) -> BayesianGame:
    """A game in which each player's trait is private.

    ``types``: one list per player, or a single list shared by all, of dicts with
      * ``name``;
      * ``theta``: a number, or one per player (concern for each; own entry ignored);
      * ``envy``, ``guilt``: numbers, dislike of being behind / ahead (default 0);
      * ``prob``: its probability (give all or none; none = equally likely);
      * ``rules``: as in ``with_traits`` but without ``player`` (it is the type's owner).
    ``prior``: joint probabilities, shape (T_1..T_n), for correlated types; replaces
    ``prob``.

    With interval payoffs, equilibria are found at the midpoints, and ``bayes_nash`` and
    ``belief_sweep`` say for each pure one whether it is ``robust``: still an equilibrium
    for every payoff in the intervals."""
    n = game.n
    if not isinstance(types, (list, tuple)) or not types:
        raise ValueError("types must be a non-empty list")
    if all(isinstance(t, dict) for t in types):
        types = [types] * n
    if len(types) != n or not all(isinstance(ts, (list, tuple)) and ts for ts in types):
        raise ValueError(f"types must be one non-empty list per player ({n}), or one shared list of types")
    shape = tuple(map(len, types))
    size = np.prod(shape, dtype=float) * game.U.size
    if size > MAX_PAYOFFS:
        raise ValueError(f"too many type combinations: {size:.0f} payoffs, the limit is {MAX_PAYOFFS}")
    U = np.empty((*shape, *game.shape, n))
    bounds = [np.empty_like(U), np.empty_like(U)] if game.has_intervals else [None, None]
    margins, strongest = [], np.zeros(n)
    for i, ts in enumerate(types):
        for k, t in enumerate(ts):
            where = f"type {k} of {game.players[i]}"
            if not isinstance(t, dict) or not {"name", "theta"} <= set(t) <= _TYPE_KEYS:
                raise ValueError(f"{where} needs 'name' and 'theta', optionally 'envy', 'guilt', 'prob' and 'rules'")
            row = _array(t["theta"], f"{where}: theta")
            if row.shape not in ((), (n,)):
                raise ValueError(f"{where}: theta must be a number or {n} numbers")
            T = np.zeros((n, n))
            T[i] = row
            rules = []
            for r in t.get("rules") or ():
                if not isinstance(r, dict) or "player" in r:
                    raise ValueError(f"{where}: a rule is a dict without 'player' (it is always the type's owner)")
                rules.append({**r, "player": i})
            at: list = [slice(None)] * n
            at[i] = k
            dislikes = {}
            for key in ("envy", "guilt"):
                x = t.get(key, 0.0)
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x):
                    raise ValueError(f"{where}: {key} must be a finite number, got {x!r}")
                dislikes[key] = x
            felt = _felt(game, T, rules, **dislikes)
            strongest[i] = max(strongest[i], dislikes["guilt"])
            U[(*at, ..., i)] = felt.U[..., i]
            if game.has_intervals:
                bounds[0][(*at, ..., i)], bounds[1][(*at, ..., i)] = felt.U_low[..., i], felt.U_high[..., i]
        given = [t.get("prob") for t in ts]
        if all(q is None for q in given):
            margins.append(np.full(len(ts), 1 / len(ts)))
        elif any(q is None or isinstance(q, bool) or not isinstance(q, (int, float)) for q in given):
            raise ValueError(f"give a numeric 'prob' for every type of {game.players[i]}, or for none")
        else:
            margins.append(np.array(given, float))
            if not abs(margins[-1].sum() - 1) < 1e-6:
                raise ValueError(f"type probabilities of {game.players[i]} sum to {margins[-1].sum():g}, not 1")
    if prior is None:
        prior = _product(margins)
    prior = _array(prior, "prior")
    return BayesianGame(U, prior, list(game.players), [[str(t["name"]) for t in ts] for ts in types],
                        [list(s) for s in game.strategies], np.broadcast_to(game.U, U.shape), *bounds, _guilt_note(game, strongest))


def _array(x: Any, what: str) -> np.ndarray:
    try:
        return np.asarray(x, float)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be numbers in a regular shape, got {x!r}") from None


def _product(margins: Sequence[np.ndarray]) -> np.ndarray:
    out = np.array(1.0)
    for m in margins:
        out = np.multiply.outer(out, m)
    return out


def _beliefs(bg: BayesianGame, prior: np.ndarray | None = None) -> list[np.ndarray]:
    """W[i][k][t] = p(t | t_i = k), an array over full type profiles."""
    prior = bg.prior if prior is None else prior
    out = []
    for i, m in enumerate(bg.U.shape[:bg.n]):
        W = np.zeros((m, *prior.shape))
        for k in range(m):
            at: list = [slice(None)] * bg.n
            at[i] = k
            W[(k, *at)] = prior[tuple(at)] / prior[tuple(at)].sum()
        out.append(W)
    return out


# --------------------------------------------------------------------- plans
def _plans(bg: BayesianGame) -> list[np.ndarray]:
    """plans[i][s, k] = the action that pure plan s of player i takes as type k."""
    sizes = [m ** len(ts) for m, ts in zip(bg.shape, bg.types)]
    if np.prod(sizes, dtype=float) > MAX_PLAN_PROFILES:
        raise ValueError(f"too many pure plans {sizes}: the limit is {MAX_PLAN_PROFILES} combinations")
    return [np.array(list(itertools.product(range(m), repeat=len(ts))))
            for m, ts in zip(bg.shape, bg.types)]


def _plan_gains(bg: BayesianGame, plans, W, worst_case: bool = False) -> np.ndarray:
    """Interim gain from every deviation (player, type, action) at every pure plan profile;
    shape (deviations, *plan profiles). All <= 0 is a Bayes-Nash equilibrium.

    ``worst_case``: the largest gain any payoffs in the intervals allow. A deviation compares
    different cells of the payoff table, so its worst case pairs the deviation's upper bounds
    with the plan's lower bounds, and this is exact, not just a bound."""
    to, at = (bg.U_high, bg.U_low) if worst_case else (bg.U, bg.U)
    out = []
    for i in range(bg.n):
        for k in range(len(bg.types[i])):
            Q = P = 0.0                         # player i's payoff by own action, others' plans
            for t in zip(*np.nonzero(W[i][k])):
                rows = [np.arange(bg.shape[j]) if j == i else plans[j][:, t[j]] for j in range(bg.n)]
                Q = Q + W[i][k][t] * to[t][..., i][np.ix_(*rows)]
                P = P + W[i][k][t] * at[t][..., i][np.ix_(*rows)]
            now = np.take(P, plans[i][:, k], axis=i)
            for b in range(bg.shape[i]):
                stays = (plans[i][:, k] == b).reshape([-1 if j == i else 1 for j in range(bg.n)])
                out.append(np.where(stays, 0.0, np.take(Q, [b], axis=i) - now))
    return np.array(out)


def normal_form(bg: BayesianGame) -> Game:
    """Harsanyi transformation: strategies are plans, payoffs are prior expectations."""
    plans = _plans(bg)
    U = sum(bg.prior[t] * bg.U[t][np.ix_(*[p[:, k] for p, k in zip(plans, t)])]
            for t in zip(*np.nonzero(bg.prior)))
    labels = [["; ".join(f"{name}: {bg.strategies[i][a]}" for name, a in zip(bg.types[i], row))
               for row in plans[i]] for i in range(bg.n)]
    return Game(U, list(bg.players), labels)


# ---------------------------------------------------------------- equilibria
def _describe(bg: BayesianGame, sigma, W) -> dict:
    """Payoffs of a behavioural profile; sigma[i][k] = distribution of type k's action."""
    games = {t: Game(bg.U[t]) for t in np.ndindex(*bg.prior.shape)}
    play = {t: [sigma[i][k] for i, k in enumerate(t)] for t in games}
    acts = {t: g.expected_payoffs(play[t]) for t, g in games.items()}
    gets = {t: Game(bg.material[t]).expected_payoffs(play[t]) for t in games}
    by_type, gap = {}, 0.0
    for i in range(bg.n):
        by_type[bg.players[i]] = rows = {}
        for k, name in enumerate(bg.types[i]):
            w = {t: W[i][k][t] for t in games if W[i][k][t] > 0}
            v = sum(q * acts[t][i] for t, q in w.items())
            dev = sum(q * games[t].deviation_payoffs(i, play[t]) for t, q in w.items())
            gap = max(gap, float(dev.max() - v))
            rows[name] = {"plays": {bg.strategies[i][a]: float(sigma[i][k][a])
                                    for a in np.flatnonzero(sigma[i][k] > 1e-9)},
                          "payoff": float(sum(q * gets[t][i] for t, q in w.items())) + 0.0,
                          "adjusted_payoff": float(v) + 0.0}
    return {"by_type": by_type,
            "payoffs": _named(bg, sum(bg.prior[t] * gets[t] for t in games)),
            "adjusted_payoffs": _named(bg, sum(bg.prior[t] * acts[t] for t in games)),
            "gap": gap}


def _mixed_2p(bg: BayesianGame, W) -> list | None:
    """Support enumeration by type for 2 players. i's payoff is linear in j's plan, so each
    choice of supports is a pair of LPs. None if there are too many supports."""
    T, m = [len(t) for t in bg.types], bg.shape
    # M[i][k][a, (l, b)]: payoff of type k's action a per unit of j's type l playing b
    M = []
    for i in range(2):
        A = np.moveaxis(bg.U[..., i], (i, 2 + i), (0, 2))              # (own type, l, a, b)
        w = np.array([W[i][k].take(k, axis=i) for k in range(T[i])])   # (own type, l)
        M.append(np.einsum("kl,klab->kalb", w, A))
    # iterated strict dominance by pure actions shrinks the supports first
    keep = [[list(range(m[i])) for _ in range(T[i])] for i in range(2)]
    changed = True
    while changed:
        changed = False
        for i in range(2):
            j = 1 - i
            for k in range(T[i]):
                for a in list(keep[i][k]):
                    for b in keep[i][k]:
                        d = M[i][k][b] - M[i][k][a]                    # (l, actions of j)
                        if b != a and sum(d[l, keep[j][l]].min() for l in range(T[j])) > 1e-9:
                            keep[i][k].remove(a)
                            changed = True
                            break
    supports = [[list(c) for c in itertools.product(*[
        [s for r in range(1, len(ks) + 1) for s in itertools.combinations(ks, r)] for ks in keep[i]])]
        if np.prod([2.0 ** len(ks) - 1 for ks in keep[i]]) <= MAX_SUPPORT_PAIRS else None for i in range(2)]
    if None in supports or len(supports[0]) * len(supports[1]) > MAX_SUPPORT_PAIRS:
        return None

    def opponent_plan(i, own, opp):
        """j's behaviour on supports ``opp`` that makes i's supports ``own`` optimal."""
        j, N = 1 - i, T[1 - i] * m[1 - i]
        eq, ub = [], []
        for l in range(T[j]):
            row = np.zeros(N + T[i])
            row[l * m[j]:(l + 1) * m[j]] = 1
            eq.append(row)
        for k in range(T[i]):
            for a in range(m[i]):
                (eq if a in own[k] else ub).append(np.r_[M[i][k][a].ravel(), -np.eye(T[i])[k]])
        bounds = [(0, 1 if b in opp[l] else 0) for l in range(T[j]) for b in range(m[j])]
        res = lp(np.zeros(N + T[i]), np.array(ub) if ub else None, np.zeros(len(ub)) if ub else None,
                 np.array(eq), np.r_[np.ones(T[j]), np.zeros(len(eq) - T[j])],
                 bounds + [(None, None)] * T[i])
        return res.x[:N].reshape(T[j], m[j]) if res.ok else None

    found = []
    for S0, S1 in itertools.product(*supports):
        y = opponent_plan(0, S0, S1)
        x = opponent_plan(1, S1, S0) if y is not None else None
        if x is None or min(x.max(axis=1).min(), y.max(axis=1).min()) > 1 - 1e-9:
            continue                                                   # infeasible, or pure
        if not any(np.allclose(x, u, atol=1e-7) and np.allclose(y, v, atol=1e-7) for u, v in found):
            found.append((x, y))
    return found


def bayes_nash(bg: BayesianGame) -> dict:
    """Bayes-Nash equilibria: all ``pure`` ones and, for 2 players when small enough, the
    ``mixed`` ones found by support enumeration (a continuum is represented only by some
    of its points); otherwise ``mixed_note`` says why they are missing.

    Each gives, per player and type, what it ``plays`` and its expected ``payoff`` given its
    belief; the prior-expected ``payoffs``; and ``gap``, the most any type could still gain
    by deviating (0 = exact). ``adjusted_*`` are the payoffs players act on. With interval
    payoffs, each pure one also says whether it is ``robust``: an equilibrium for every
    payoff in the intervals."""
    W, plans = _beliefs(bg), _plans(bg)
    scale = max(1.0, float(np.abs(bg.U).max()))
    ok = np.all(_plan_gains(bg, plans, W) <= 1e-9 * scale, axis=0)
    out: dict = {"pure": [_describe(bg, [np.eye(m)[p[s]] for m, p, s in zip(bg.shape, plans, prof)], W)
                          for prof in np.argwhere(ok)]}
    if bg.note:
        out["note"] = bg.note
    if bg.U_low is not None:
        safe = np.all(_plan_gains(bg, plans, W, worst_case=True) <= 1e-9 * scale, axis=0)
        for entry, prof in zip(out["pure"], np.argwhere(ok)):
            entry["robust"] = bool(safe[tuple(prof)])
    mixed = _mixed_2p(bg, W) if bg.n == 2 else None
    if mixed is None:
        out["mixed_note"] = ("mixed equilibria are only computed for 2 players" if bg.n != 2 else
                             "too many combinations of types and strategies to enumerate mixed equilibria")
        return out
    out["mixed"] = [d for d in (_describe(bg, s, W) for s in mixed) if d["gap"] <= 1e-7 * scale]
    return out


# -------------------------------------------------------------------- beliefs
def belief_sweep(bg: BayesianGame, type_name: str, vary: Sequence[str | int] | None = None,
                 low: float = 0.0, high: float = 1.0) -> dict:
    """How sure must players be that others are of type ``type_name`` before behaviour changes?

    The probability q of that type moves from ``low`` to ``high`` for each player in ``vary``
    (default: everyone who has it and at least one other type); their other types keep
    their relative odds. Returns the exact ``thresholds``, the pure Bayes-Nash equilibria
    in each of the ``segments`` between them, and each equilibrium's interval of q. With
    interval payoffs, ``robust`` is the part of that interval in which the equilibrium
    survives every payoff allowed, or None.

    Needs independent types, and at most one varying opponent per player: only then
    is the equilibrium condition linear in q. A type of probability 0 (at q = 0 or 1)
    is still required to play a best response. Mixed equilibria are not tracked."""
    if not 0 <= low < high <= 1:
        raise ValueError(f"need 0 <= low < high <= 1, got {low}, {high}")
    margins = [bg.marginal(i) for i in range(bg.n)]
    if not np.allclose(_product(margins), bg.prior, atol=1e-9):
        raise ValueError("belief_sweep needs independent types; this prior is correlated")
    if vary is None:
        who = [i for i in range(bg.n) if type_name in bg.types[i] and len(bg.types[i]) > 1]
    else:
        who = sorted({_index(bg.players, p, "player") for p in vary})
    if not who:
        raise ValueError(f"no player has type {type_name!r} and another type to trade it off against")
    for i in who:
        if type_name not in bg.types[i] or len(bg.types[i]) < 2:
            raise ValueError(f"{bg.players[i]} needs type {type_name!r} and at least one other; "
                             f"has {bg.types[i]}")
    if len(who) > 2 or (len(who) == 2 and bg.n > 2):
        raise ValueError("with more than 2 players, vary one player's probability at a time")

    def beliefs_at(q):
        """Conditional beliefs, defined even for types of probability 0."""
        ms = list(margins)
        for i in who:
            k = bg.types[i].index(type_name)
            m = ms[i].copy()
            m[k] = 0
            m *= (1 - q) / m.sum()
            m[k] = q
            ms[i] = m
        return [np.array([_product([np.eye(len(ms[j]))[k] if j == i else ms[j] for j in range(bg.n)])
                          for k in range(len(ms[i]))]) for i in range(bg.n)]

    plans = _plans(bg)
    g0 = _plan_gains(bg, plans, beliefs_at(0.0))
    g1 = _plan_gains(bg, plans, beliefs_at(1.0)) - g0                   # linear in q
    tol = 1e-9 * max(1.0, float(np.abs(bg.U).max()))
    if bg.U_low is not None:
        r0 = _plan_gains(bg, plans, beliefs_at(0.0), worst_case=True)
        r1 = _plan_gains(bg, plans, beliefs_at(1.0), worst_case=True) - r0
    equilibria = []
    for s in np.ndindex(*g0.shape[1:]):
        iv = _interval(g0[(slice(None), *s)], g1[(slice(None), *s)], low, high, tol, strict=False)
        if iv:
            plan = {bg.players[i]: {name: bg.strategies[i][a] for name, a in zip(bg.types[i], plans[i][s[i]])}
                    for i in range(bg.n)}
            equilibria.append({"plan": plan, "from": iv[0], "to": iv[1]})
            if bg.U_low is not None:
                safe = _interval(r0[(slice(None), *s)], r1[(slice(None), *s)], low, high, tol, strict=False)
                equilibria[-1]["robust"] = {"from": safe[0], "to": safe[1]} if safe else None
    thresholds, segments = _segments(equilibria, low, high)
    return {"type": type_name, "vary": [bg.players[i] for i in who], "low": float(low), "high": float(high),
            "thresholds": thresholds,
            "segments": [{"from": a, "to": b, "pure": [e["plan"] for e in inside]} for a, b, inside in segments],
            "equilibria": equilibria, **({"note": bg.note} if bg.note else {})}
