"""Repeated games: the same game played forever by players who discount the future.

A payoff stream x_0, x_1, ... is worth (1 - delta) * sum_t delta^t x_t, so it is on the same
scale as one round. delta in [0, 1) is patience: 0 cares only about today. Equivalently,
delta is the chance that there is another round.

Four questions:

  * ``folk_theorem``: which average payoffs can very patient players sustain at all?
  * ``critical_discount``: how patient must they be to keep playing a given profile?
  * ``repeated_strategies`` / ``patience_sweep``: do particular strategies (tit-for-tat,
    grim trigger, ...) form an equilibrium, and for which delta?
  * ``learn_strategy``: which strategy is somebody playing, judging by their moves?

Strategies are finite automata (``Machine``). Two standards are checked: *Nash*, where
nobody gains by deviating from the start, and *subgame-perfect*, where nobody gains after any
history either, so that threats are credible. Everyone observes all past actions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .deviation import lp
from .equilibria import maxmin, nash_2p, pure_nash
from .game import Game
from .traits import _index, _named, _segments

MAX_STATES = 400
STRATEGIES = ("grim_trigger", "tit_for_tat", "win_stay_lose_shift", "always_target", "always_punishment")


# ------------------------------------------------------------- patient players
def folk_theorem(game: Game, payoffs: Sequence[float]) -> dict:
    """Can sufficiently patient players sustain these average payoffs?

    ``feasible``: some lottery over pure profiles gives them (``distribution``).
    ``above_security``: every player gets strictly more than their maxmin value.
    ``above_nash``: every player gets strictly more than in some stage-game Nash equilibrium.

    ``sustainable`` is True when a folk theorem applies (Friedman: feasible and above_nash;
    Fudenberg-Maskin for 2 players: feasible and above_security), False when no
    equilibrium can give these payoffs (infeasible, or below someone's maxmin), and None
    when neither settles it."""
    v = np.asarray(payoffs, float)
    if v.shape != (game.n,) or not np.isfinite(v).all():
        raise ValueError(f"payoffs must be {game.n} finite numbers")
    scale = max(1.0, float(np.abs(game.U).max()))
    tol = 1e-7 * scale
    V = game.U.reshape(-1, game.n)
    # smallest t with |lottery payoffs - v| <= t
    ones = np.ones((game.n, 1))
    res = lp(np.r_[np.zeros(len(V)), 1.0], np.r_[np.c_[V.T, -ones], np.c_[-V.T, -ones]], np.r_[v, -v],
             np.r_[np.ones(len(V)), 0.0][None, :], [1.0], [(0, 1)] * len(V) + [(0, None)])
    if not res.ok:
        raise RuntimeError(f"LP failed: {res.status}")
    feasible = bool(res.value <= tol)
    security = np.array([maxmin(game, i)[1] for i in range(game.n)])
    above_security = bool(np.all(v > security + tol))
    above_nash = any(np.all(v > e + tol) for e in _stage_nash(game))
    if not feasible or np.any(v < security - tol):
        verdict = False
    elif above_nash or (above_security and game.n == 2):
        verdict = True
    else:
        verdict = None
    out = {"payoffs": _named(game, v), "security": _named(game, security), "feasible": feasible,
           "above_security": above_security, "above_nash": bool(above_nash), "sustainable": verdict}
    if feasible:
        mu = res.x[:-1].reshape(game.shape)
        out["distribution"] = {" , ".join(game.profile_label(p)): float(mu[p])
                               for p in zip(*np.nonzero(mu > 1e-9))}
    return out


def _stage_nash(game: Game) -> list[np.ndarray]:
    """Payoffs of the stage-game Nash equilibria: pure, plus mixed for small 2-player games."""
    out = [game.U[p] for p in pure_nash(game)]
    if game.n == 2:
        out += [game.expected_payoffs(s) for s in nash_2p(game) or []]
    return out


def _profile(game: Game, ref: Any, what: str) -> tuple[int, ...]:
    if not isinstance(ref, (list, tuple)) or len(ref) != game.n:
        raise ValueError(f"{what} needs one strategy per player ({game.n}), got {ref!r}")
    return tuple(_index(game.strategies[i], s, f"strategy of {game.players[i]}") for i, s in enumerate(ref))


def critical_discount(game: Game, profile: Sequence | None = None) -> list[dict]:
    """How patient must players be to play ``profile`` every round (default: every pure
    profile)? Each entry gives, for the whole profile and ``by_player``:

      * ``sufficient``: smallest delta at which the threat "deviate and we play your worst
        stage Nash equilibrium forever" works. That is a subgame-perfect equilibrium.
        Only deviations that pay are punished: a player who prefers the punishment to the
        profile would provoke plain ``grim_trigger``, which reacts to every deviation.
        None if no Nash threat works. Mixed threats are used for 2-player games only.
      * ``necessary``: below this delta no strategies whatsoever sustain the profile,
        since nobody can be held under their maxmin value. None = impossible for any delta < 1.

    Sorted by ``sufficient``, then ``necessary``, then highest total payoff. Players may have
    different patience: compare each one's delta with their own entry."""
    profiles = list(np.ndindex(*game.shape)) if profile is None else [_profile(game, profile, "profile")]
    tol = 1e-9 * max(1.0, float(np.abs(game.U).max()))
    security = [maxmin(game, i)[1] for i in range(game.n)]
    nash = _stage_nash(game)
    threat = np.min(nash, axis=0) if nash else [np.inf] * game.n

    def needed(gain, now, punished):
        if gain <= tol:
            return 0.0
        # (1 - d) * (now + gain) + d * punished <= now
        return float(gain / (now + gain - punished)) if now > punished + tol else None

    def worst(values):
        return None if None in values else max(values)

    out = []
    for p in profiles:
        rows = {}
        for i in range(game.n):
            now = float(game.U[p][i])
            gain = float(game.U[(*p[:i], slice(None), *p[i + 1:], i)].max()) - now
            rows[game.players[i]] = {"temptation": max(gain, 0.0) + 0.0,
                                     "sufficient": needed(gain, now, threat[i]),
                                     "necessary": needed(gain, now, security[i])}
        out.append({"profile": list(game.profile_label(p)), "payoffs": _named(game, game.U[p]),
                    "sufficient": worst([r["sufficient"] for r in rows.values()]),
                    "necessary": worst([r["necessary"] for r in rows.values()]), "by_player": rows})
    key = lambda x: 2.0 if x is None else x
    return sorted(out, key=lambda e: (key(e["sufficient"]), key(e["necessary"]), -sum(e["payoffs"].values())))


# ------------------------------------------------------------------- automata
@dataclass
class Machine:
    """A strategy as an automaton. In state q it plays action ``play[q]``, then moves to
    ``step[q, k]``, where k is the flat index of the action profile just played
    (``np.ravel_multi_index(profile, game.shape)``). It starts in state 0."""
    play: np.ndarray
    step: np.ndarray

    def __post_init__(self):
        self.play, self.step = np.asarray(self.play), np.asarray(self.step)


def machine(game: Game, i: int, name: str, target: tuple[int, ...], punishment: tuple[int, ...],
            punish_rounds: int | None = None) -> Machine:
    """Player i's version of a named strategy, built around a ``target`` and a
    ``punishment`` profile:

      * ``grim_trigger``: play the target until anybody leaves it, then the punishment
        forever, or for ``punish_rounds`` rounds before trying the target again;
      * ``tit_for_tat``: play the target if all others did so last round, else the punishment;
      * ``win_stay_lose_shift``: play the target after a round in which everyone played
        the target or everyone played the punishment, else the punishment;
      * ``always_target`` / ``always_punishment``: ignore history."""
    profiles = np.array(list(np.ndindex(*game.shape)))
    on_target = np.all(profiles == target, axis=1)
    play = [target[i], punishment[i]]
    if name == "grim_trigger":
        k = punish_rounds or 1
        step = np.empty((k + 1, len(profiles)), int)
        step[0] = np.where(on_target, 0, 1)
        for q in range(1, k + 1):
            step[q] = 1 if punish_rounds is None else (q + 1) % (k + 1)
        return Machine([target[i]] + [punishment[i]] * k, step)
    if name == "tit_for_tat":
        others = [j for j in range(game.n) if j != i]
        ok = np.all(profiles[:, others] == np.array(target)[others], axis=1)
        return Machine(play, np.tile(np.where(ok, 0, 1), (2, 1)))
    if name == "win_stay_lose_shift":
        ok = on_target | np.all(profiles == punishment, axis=1)
        return Machine(play, np.tile(np.where(ok, 0, 1), (2, 1)))
    if name in ("always_target", "always_punishment"):
        return Machine([play[name == "always_punishment"]], np.zeros((1, len(profiles)), int))
    raise ValueError(f"unknown strategy {name!r}; expected one of {', '.join(STRATEGIES)}")


class _Automaton:
    """All players' machines together, on every joint state some history can reach."""

    def __init__(self, game: Game, machines: Sequence[Machine]):
        self.game, n, K = game, game.n, int(np.prod(game.shape))
        for i, m in enumerate(machines):
            s = len(m.play)
            if m.play.ndim != 1 or s == 0 or m.step.shape != (s, K):
                raise ValueError(f"machine of {game.players[i]}: step must have shape ({s}, {K}), got {m.step.shape}")
            if not (np.issubdtype(m.play.dtype, np.integer) and np.issubdtype(m.step.dtype, np.integer)
                    and 0 <= m.play.min() and m.play.max() < game.shape[i]
                    and 0 <= m.step.min() and m.step.max() < s):
                raise ValueError(f"machine of {game.players[i]}: actions or states out of range")
        self.states = [(0,) * n]
        index, after = {self.states[0]: 0}, []
        for q in self.states:                                    # grows while we iterate
            moves = np.stack([m.step[q[i]] for i, m in enumerate(machines)], axis=1)
            uniq, inverse = np.unique(moves, axis=0, return_inverse=True)
            ids = []
            for r in map(tuple, uniq.tolist()):
                if r not in index:
                    index[r] = len(self.states)
                    self.states.append(r)
                    if len(self.states) > MAX_STATES:
                        raise ValueError(f"the strategies need more than {MAX_STATES} joint states")
                ids.append(index[r])
            after.append(np.array(ids)[inverse.ravel()])
        after = np.array(after)                                  # (state, flat profile) -> state
        self.act = np.array([[m.play[q[i]] for i, m in enumerate(machines)] for q in self.states])
        flat = np.ravel_multi_index(self.act.T, game.shape)
        S = np.arange(len(self.states))
        self.U = game.U.reshape(K, n)[flat]                      # (state, player), as prescribed
        self.next = after[S, flat]
        self.dev_U, self.dev_next = [], []                       # [i][state, own action]
        for i in range(n):
            prof = np.repeat(self.act[:, None, :], game.shape[i], axis=1)
            prof[:, :, i] = np.arange(game.shape[i])
            k = np.ravel_multi_index(np.moveaxis(prof, 2, 0), game.shape)
            self.dev_U.append(game.U.reshape(K, n)[k, i])
            self.dev_next.append(after[S[:, None], k])

    def _values(self, now, nxt, delta):
        A = np.eye(len(nxt))
        A[np.arange(len(nxt)), nxt] -= delta
        return np.linalg.solve(A, (1 - delta) * now)

    def check(self, delta: float) -> dict:
        """Values, the best gain from deviating at the start (Nash) and after the worst
        history (subgame perfection), and where the latter happens."""
        V = self._values(self.U, self.next, delta)
        S = np.arange(len(self.states))
        tol = 1e-10 * max(1.0, float(np.abs(self.game.U).max()))
        nash, perfect, where = [], 0.0, None
        for i in range(self.game.n):
            Q = (1 - delta) * self.dev_U[i] + delta * V[self.dev_next[i], i]
            gain = Q.max(axis=1) - V[:, i]                       # one-shot deviations suffice
            q = int(gain.argmax())
            if gain[q] > max(perfect, tol):
                perfect, where = float(gain[q]), (i, q, int(Q[q].argmax()))
            # best reply to the others' machines, by policy iteration
            policy, best = self.act[:, i].copy(), V[:, i]
            for _ in range(1000):
                Q = (1 - delta) * self.dev_U[i] + delta * best[self.dev_next[i]]
                better = Q.max(axis=1) > Q[S, policy] + tol
                if not better.any():
                    break
                policy[better] = Q.argmax(axis=1)[better]
                best = self._values(self.dev_U[i][S, policy], self.dev_next[i][S, policy], delta)
            nash.append(max(0.0, float(best[0] - V[0, i])))
        return {"V": V, "nash": np.array(nash), "perfect": perfect, "where": where}


def _setup(game, strategies, target, punishment, punish_rounds):
    if punish_rounds is not None and (isinstance(punish_rounds, bool) or not isinstance(punish_rounds, int)
                                      or not 1 <= punish_rounds < MAX_STATES):
        raise ValueError(f"punish_rounds must be a whole number from 1 to {MAX_STATES - 1}, or None for forever")
    target = _profile(game, target, "target")
    punishment = _punishment(game, punishment)
    if isinstance(strategies, (str, Machine)):
        strategies = [strategies] * game.n
    if not isinstance(strategies, (list, tuple)) or len(strategies) != game.n:
        raise ValueError(f"strategies must be one strategy, or one per player ({game.n})")
    machines = [s if isinstance(s, Machine) else machine(game, i, s, target, punishment, punish_rounds)
                for i, s in enumerate(strategies)]
    return _Automaton(game, machines), target, punishment


def _punishment(game: Game, punishment) -> tuple[int, ...]:
    if punishment is not None:
        return _profile(game, punishment, "punishment")
    ne = pure_nash(game)
    if len(ne) != 1:
        raise ValueError(f"the game has {len(ne)} pure Nash equilibria, not exactly one: "
                         "say which 'punishment' profile to use")
    return ne[0]


def _tolerance(game: Game) -> float:
    return 1e-9 * max(1.0, float(np.abs(game.U).max()))


def repeated_strategies(game: Game, strategies, target: Sequence, delta: float,
                        punishment: Sequence | None = None, punish_rounds: int | None = None) -> dict:
    """Play out repeated-game strategies at patience ``delta`` and test them.

    ``strategies``: a name from ``STRATEGIES`` (see ``machine``) or a ``Machine``; one for
    everybody or one per player. ``target`` / ``punishment``: the pure profiles they are built
    from; the punishment defaults to the stage game's only pure Nash equilibrium.

    Returns the ``path`` of play (``start`` once, then ``cycle`` forever), discounted average
    ``payoffs``, whether it is ``nash`` and ``subgame_perfect``, each player's best gain from
    deviating (``deviation_gain``) and, if a threat is not credible, a ``weak_point``: a
    situation in which a player would rather not do what the strategy prescribes."""
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not 0 <= delta < 1:
        raise ValueError(f"delta must be in [0, 1), got {delta!r}")
    A, target, punishment = _setup(game, strategies, target, punishment, punish_rounds)
    r, tol = A.check(delta), _tolerance(game)
    seen, q = [], 0
    while q not in seen:
        seen.append(q)
        q = int(A.next[q])
    path = [list(game.profile_label(A.act[s])) for s in seen]
    out = {"delta": float(delta), "target": list(game.profile_label(target)),
           "punishment": list(game.profile_label(punishment)),
           "path": {"start": path[:seen.index(q)], "cycle": path[seen.index(q):]},
           "payoffs": _named(game, r["V"][0]), "nash": bool(r["nash"].max() <= tol),
           "subgame_perfect": bool(r["perfect"] <= tol), "deviation_gain": _named(game, r["nash"])}
    if not out["subgame_perfect"]:
        i, s, b = r["where"]
        out["weak_point"] = {"player": game.players[i], "when_play_should_be": list(game.profile_label(A.act[s])),
                             "prefers": game.label(i, b), "gain": r["perfect"]}
    return out


def patience_sweep(game: Game, strategies, target: Sequence, punishment: Sequence | None = None,
                   punish_rounds: int | None = None, low: float = 0.0, high: float = 0.99,
                   grid: int = 100) -> dict:
    """For which patience are these strategies (as in ``repeated_strategies``) an equilibrium?

    Returns the ``thresholds`` where the answer changes and the ``segments`` between them.
    Changes are located on a grid and refined by bisection, so a condition that holds only
    inside one grid step, or at a single delta, is missed."""
    if not 0 <= low < high < 1:
        raise ValueError(f"need 0 <= low < high < 1, got {low}, {high}")
    A, target, punishment = _setup(game, strategies, target, punishment, punish_rounds)
    tol = _tolerance(game)

    def holds(d):
        r = A.check(d)
        return bool(r["nash"].max() <= tol), bool(r["perfect"] <= tol)

    ds = np.linspace(low, high, grid + 1)
    flags = [holds(d) for d in ds]
    entries = []
    for k, name in enumerate(("nash", "subgame_perfect")):
        start = low if flags[0][k] else None
        for a, b, fa, fb in zip(ds, ds[1:], flags, flags[1:]):
            if fa[k] == fb[k]:
                continue
            for _ in range(40):
                mid = (a + b) / 2
                a, b = (mid, b) if holds(mid)[k] == fa[k] else (a, mid)
            if fb[k]:
                start = b
            else:
                entries.append({"what": name, "from": start, "to": a})
                start = None
        if start is not None:
            entries.append({"what": name, "from": start, "to": high})
    thresholds, segments = _segments(entries, low, high)
    return {"target": list(game.profile_label(target)), "punishment": list(game.profile_label(punishment)),
            "low": float(low), "high": float(high), "thresholds": thresholds,
            "segments": [{"from": a, "to": b, **{k: any(e["what"] == k for e in inside)
                                                for k in ("nash", "subgame_perfect")}}
                         for a, b, inside in segments]}


# ------------------------------------------------------ learning who you face
def _likelihoods(game, player, history, target, candidates, punishment, noise):
    """(player index, candidate names, observed profiles, L, machines, their states now), with
    L[t][c] = distribution of the player's action in round t under candidate c, given what
    really happened before t. The last row of L is the round after the history."""
    i = _index(game.players, player, "player")
    if isinstance(noise, bool) or not isinstance(noise, (int, float)) or not 0 <= noise < 1:
        raise ValueError(f"noise must be in [0, 1), got {noise!r}")
    names = list(candidates)
    if not names or len(set(names)) != len(names):
        raise ValueError("candidates must be a non-empty list of different strategies")
    target, punishment = _profile(game, target, "target"), _punishment(game, punishment)
    rounds = [_profile(game, p, f"history[{t}]") for t, p in enumerate(history)]
    machines = [machine(game, i, name, target, punishment) for name in names]
    m, state, L = game.shape[i], [0] * len(names), []
    for t in range(len(rounds) + 1):
        slip = noise / (m - 1) if m > 1 else 0.0
        row = np.full((len(names), m), slip)
        for c, M in enumerate(machines):
            row[c, M.play[state[c]]] = 1 - noise if m > 1 else 1.0
        L.append(row)
        if t < len(rounds):
            k = int(np.ravel_multi_index(rounds[t], game.shape))
            state = [int(M.step[q, k]) for M, q in zip(machines, state)]
    return i, names, rounds, L, machines, state


def _prior(prior, names) -> np.ndarray:
    if prior is None:
        return np.full(len(names), 1 / len(names))
    try:
        p = np.asarray(prior, float)
    except (TypeError, ValueError):
        p = np.array(np.nan)
    if p.shape != (len(names),) or not np.all(p >= 0) or not abs(p.sum() - 1) < 1e-6:
        raise ValueError(f"prior must be {len(names)} probabilities that sum to 1")
    return p / p.sum()


def learn_strategy(game: Game, player: str | int, history: Sequence[Sequence], target: Sequence,
                   candidates: Sequence[str] = STRATEGIES, prior: Sequence[float] | None = None,
                   punishment: Sequence | None = None, noise: float = 0.05) -> dict:
    """Which strategy is ``player`` using, judging by the profiles played so far?

    Bayes' rule over ``candidates`` (names from ``STRATEGIES``; ``prior`` defaults to equal).
    ``noise`` is the chance that a move is a slip, evenly spread over the other actions;
    with 0 a single surprise rules a strategy out. Returns ``beliefs`` now, the ``trace`` of
    beliefs after each round, and the forecast ``next_move``."""
    i, names, rounds, L, *_ = _likelihoods(game, player, history, target, candidates, punishment, noise)
    p = _prior(prior, names)
    trace = []
    for t, profile in enumerate(rounds):
        p = p * L[t][:, profile[i]]
        if p.sum() <= 0:
            raise ValueError(f"no candidate explains round {t + 1}; add candidates or allow noise > 0")
        p = p / p.sum()
        trace.append(dict(zip(names, p.tolist())))
    return {"player": game.players[i], "beliefs": dict(zip(names, p.tolist())), "trace": trace,
            "next_move": dict(zip(game.strategies[i], (p @ L[-1]).tolist()))}


def strategy_network(game: Game, player: str | int, history: Sequence[Sequence], target: Sequence,
                     candidates: Sequence[str] = STRATEGIES, prior: Sequence[float] | None = None,
                     punishment: Sequence | None = None, noise: float = 0.05) -> tuple[dict, dict]:
    """The same inference as a Bayesian network for the companion package ``bayesq``
    (https://github.com/yamaceay/bayes): (network spec, evidence), both plain dicts.

        net = bayesq.BayesNet(spec)
        net.predict_proba("Strategy", evidence)                   # = learn_strategy's beliefs
        net.explain("Strategy=tit_for_tat", evidence)             # which round changed my mind?

    Each round's probabilities already use what was really played before it, so always pass
    evidence about the rounds as observed here, not hypothetical moves."""
    i, names, rounds, L, *_ = _likelihoods(game, player, history, target, candidates, punishment, noise)
    spec: dict = {"Strategy": {"states": names, "cpt": _prior(prior, names).tolist()}}
    for t in range(len(rounds)):
        spec[f"Round{t + 1}"] = {"states": list(game.strategies[i]), "parents": ["Strategy"],
                                 "cpt": {name: L[t][c].tolist() for c, name in enumerate(names)}}
    return spec, {f"Round{t + 1}": game.strategies[i][p[i]] for t, p in enumerate(rounds)}
