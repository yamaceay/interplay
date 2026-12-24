"""Best reply to somebody whose strategy you are unsure about.

``learn_strategy`` says who you are probably facing; this module says what to do about it
in a 2-player repeated game. The best move weighs three things: today's payoff, how each
possible opponent will react, and what their reaction will teach you.

The candidates are deterministic, so from now on each of their moves either rules a
candidate out or leaves the odds among the rest unchanged. The situations you can reach
are therefore finite and the optimal plan is computed exactly. The price of this is one
assumption: past moves may have been slips (``noise``), but future ones are not.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .game import Game
from .repeated import STRATEGIES, _likelihoods, learn_strategy


class _Plan:
    """Optimal play against machines with odds ``w``, by policy iteration.

    A situation is a tuple with each candidate's machine state, or None once ruled out.
    With ``watch=False`` nothing is ever ruled out: you know how each candidate would
    react to your moves but never see which one you face."""

    def __init__(self, U, machines, start, w, delta, watch=True):
        # U[a, b]: my payoff; machine steps are indexed [state, my action, their action]
        self.states, index = [tuple(start)], {tuple(start): 0}
        m = U.shape[0]
        rewards, moves = [], []
        for s in self.states:                                    # grows while we iterate
            alive = [c for c, q in enumerate(s) if q is not None]
            odds = np.array([w[c] for c in alive]) / sum(w[c] for c in alive)
            theirs = [int(machines[c][0][s[c]]) for c in alive]
            rewards.append(U[:, theirs] @ odds)
            row = []
            for a in range(m):
                step = {c: int(machines[c][1][s[c], a, b]) for c, b in zip(alive, theirs)}
                groups = [(b, [c for c, x in zip(alive, theirs) if x == b]) for b in sorted(set(theirs))] \
                    if watch else [(None, alive)]
                out = {}
                for b, group in groups:
                    nxt = tuple(step[c] if c in group else None for c in range(len(s)))
                    if nxt not in index:
                        index[nxt] = len(self.states)
                        self.states.append(nxt)
                    out[b] = (index[nxt], sum(odds[alive.index(c)] for c in group))
                row.append(out)
            moves.append(row)
        self.moves, S = moves, len(self.states)
        P = np.zeros((S, m, S))
        for s, row in enumerate(moves):
            for a, out in enumerate(row):
                for nxt, p in out.values():
                    P[s, a, nxt] += p
        R, tol = np.array(rewards), 1e-10 * max(1.0, float(np.abs(U).max()))
        self.policy = R.argmax(axis=1)
        for _ in range(1000):
            r, now = np.arange(S), self.policy
            V = np.linalg.solve(np.eye(S) - delta * P[r, now], (1 - delta) * R[r, now])
            self.Q = (1 - delta) * R + delta * P @ V
            better = self.Q.max(axis=1) > self.Q[r, now] + tol
            if not better.any():
                break
            self.policy = np.where(better, self.Q.argmax(axis=1), now)
        # equally good moves: always take the first, so that plans are reproducible
        self.policy = (self.Q >= self.Q.max(axis=1, keepdims=True) - 10 * tol).argmax(axis=1)
        self.value = float(self.Q[0].max())
        self.immediate = R[0]


def best_reply(game: Game, player: str | int, history: Sequence[Sequence], target: Sequence, delta: float,
               candidates: Sequence[str] = STRATEGIES, prior: Sequence[float] | None = None,
               punishment: Sequence | None = None, noise: float = 0.05) -> dict:
    """What should the other player do against ``player``, whose strategy is uncertain?

    Arguments are those of ``learn_strategy``, plus your patience ``delta``. Payoffs are
    discounted averages from the coming round on. Returns

      * ``best_move`` and, for every move, its payoff ``this_round`` and its ``value`` if you
        play optimally afterwards;
      * ``value`` of the best plan, between ``without_watching`` (the best you could do if you
        never saw the other's moves) and ``if_known`` (if you were told their strategy now).
        ``value - without_watching`` is what learning from play is worth, and
        ``if_known - value`` is the most you should pay to be told;
      * ``is_test``: the best move pays only because you will see the reaction to it;
      * ``plan``: how play unfolds against each candidate if you follow the best plan
        (``start`` once, then ``cycle`` forever), and what that is worth;
      * ``beliefs`` and ``fit``, as in ``learn_strategy``. If ``fit["none_fit"]`` is True, no
        candidate explains the history, and the advice above rests on a wrong picture.

    Assumes the other player makes no slips from now on. With equally good moves, the
    first one is reported."""
    if game.n != 2:
        raise ValueError("best_reply is for 2-player games")
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not 0 <= delta < 1:
        raise ValueError(f"delta must be in [0, 1), got {delta!r}")
    learned = learn_strategy(game, player, history, target, candidates, prior, punishment, noise)
    beliefs = learned["beliefs"]
    them, names, _, _, machines, now = _likelihoods(game, player, history, target, candidates, punishment, noise)
    me = 1 - them
    U = np.moveaxis(game.U[..., me], me, 0)                      # [my action, their action]
    seen = [(M.play, np.moveaxis(M.step.reshape(-1, *game.shape), 1 + me, 1)) for M in machines]
    keep = [c for c, name in enumerate(names) if beliefs[name] > 0]
    names, w = [names[c] for c in keep], np.array([beliefs[names[c]] for c in keep])
    seen, now = [seen[c] for c in keep], [now[c] for c in keep]

    best = _Plan(U, seen, now, w, delta)
    blind = _Plan(U, seen, now, w, delta, watch=False)
    known = [_Plan(U, [M], [q], [1.0], delta).value for M, q in zip(seen, now)]
    a = int(best.policy[0])
    tol = 1e-8 * max(1.0, float(np.abs(U).max()))

    plan = {}
    for c, name in enumerate(names):
        s, visited, path, payoff = 0, [], [], []
        while s not in visited:
            visited.append(s)
            x, b = int(best.policy[s]), int(seen[c][0][best.states[s][c]])
            path.append([game.label(0, x), game.label(1, b)] if me == 0 else [game.label(0, b), game.label(1, x)])
            payoff.append(U[x, b])
            s = best.moves[s][x][b][0]
        k = visited.index(s)
        d = delta ** np.arange(len(path))
        cycle = float(d[k:] @ payoff[k:]) / (1 - delta ** (len(path) - k))
        plan[name] = {"start": path[:k], "cycle": path[k:],
                      "value": float((1 - delta) * (d[:k] @ np.array(payoff[:k]) + cycle))}
    return {"player": game.players[me], "against": game.players[them], "delta": float(delta),
            "best_move": game.label(me, a),
            "moves": {game.label(me, x): {"this_round": float(best.immediate[x]), "value": float(best.Q[0, x])}
                      for x in range(game.shape[me])},
            "value": best.value, "without_watching": blind.value, "if_known": float(w @ known / w.sum()),
            "is_test": bool(blind.Q[0, a] < blind.value - tol), "plan": plan, "beliefs": beliefs,
            "fit": learned["fit"]}
