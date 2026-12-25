"""Learning to play big trees: counterfactual regret minimization (CFR).

The idea of ``regret_matching`` in dynamics.py, once per situation: each player keeps score of
how much better every action would have done there, and plays the ones they regret not
having played (Zinkevich et al. 2007). No table, no linear program: the work per round grows
with the tree, for any number of players. This is how large poker games are solved.

What it promises depends on the game, so every result says how good it really is:

  * two players, one wins what the other loses: the average play approaches optimal play
    (but ``solve_zero_sum`` is exact and usually faster);
  * any other game: the separate plans often come close to an equilibrium, without a promise.
    Only the average of the *joint* play is sure to settle, on a coarse correlated equilibrium.

So its place is where ``subgame_perfect`` gives up: big trees that are not zero-sum, or in which
three or more players move without seeing everything.
"""
from __future__ import annotations

import numpy as np

from .proof import _proof
from .traits import _named
from .tree import CHANCE, END, GameTree, _said


class _Player:
    """One player's moves as sequences: 0 = none yet, then the actions of each situation side by
    side, situations with a shorter own history first."""
    def __init__(self, tree: GameTree, i: int):
        self.infos = sorted((q for q, x in enumerate(tree.infos) if x.player == i), key=lambda q: len(tree.infos[q].before))
        n = np.array([len(tree.infos[q].actions) for q in self.infos], int)
        self.first = 1 + np.r_[0, np.cumsum(n)[:-1]].astype(int) if len(n) else n
        self.n, self.size = n, 1 + int(n.sum())
        self.start = dict(zip(self.infos, self.first))
        self.before = np.array([self.start[b[-1][0]] + b[-1][1] if (b := tree.infos[q].before) else 0 for q in self.infos], int)
        self.up = np.r_[0, np.repeat(self.before, n)].astype(int)      # sequence -> the one before it
        depth = np.array([len(tree.infos[q].before) for q in self.infos], int)
        cuts = np.r_[np.flatnonzero(np.diff(depth, prepend=-1)), len(depth)]
        self.levels = [(slice(a, b), slice(self.first[a], self.first[b - 1] + n[b - 1])) for a, b in zip(cuts, cuts[1:])]

    def share(self, score):
        """Each situation's actions in proportion to ``score`` (>= 0); evenly if all are 0."""
        out = np.ones(self.size)
        if len(self.n):
            total = np.repeat(np.add.reduceat(score[1:], self.first - 1), self.n)
            out[1:] = np.where(total > 0, score[1:] / np.where(total > 0, total, 1), 1 / np.repeat(self.n, self.n))
        return out

    def weights(self, sigma):
        """Probability that the player's own choices allow each sequence."""
        x = np.ones(self.size)
        for _, s in self.levels:
            x[s] = x[self.up[s]] * sigma[s]
        return x

    def values(self, gains, sigma=None):
        """(value of the start, value of each sequence) given what the ends below it pay; with
        ``sigma`` None, for the best answer."""
        worth = gains.copy()
        for qs, s in self.levels[::-1]:
            at = self.first[qs] - s.start
            v = np.maximum.reduceat(worth[s], at) if sigma is None else np.add.reduceat(worth[s] * sigma[s], at)
            worth += np.bincount(self.before[qs], v, self.size)
        return worth[0], worth


class _Ends:
    def __init__(self, tree: GameTree):
        self.players = [_Player(tree, i) for i in range(tree.n)]
        own, luck, ends = np.zeros((len(tree.nodes), tree.n), int), np.ones(len(tree.nodes)), []
        for k, x in enumerate(tree.nodes):                        # parents come first
            if x.player == END:
                ends.append(k)
                continue
            c = x.children
            own[c], luck[c] = own[k], luck[k]
            if x.player == CHANCE:
                luck[c] *= x.probs
            else:
                own[c, x.player] = self.players[x.player].start[x.info] + np.arange(len(c))
        self.ends, self.seq, self.luck, self.U = ends, own[ends].T, luck[ends], tree.U[ends]

    def gains(self, weights, i, pay=None):
        """What each of player i's sequences brings at the ends right below it, against the others."""
        w = self.luck * (self.U[:, i] if pay is None else pay)
        for j, x in enumerate(weights):
            if j != i:
                w = w * x[self.seq[j]]
        return np.bincount(self.seq[i], w, self.players[i].size)

    def payoffs(self, weights, pay):
        return self.luck * np.prod([w[s] for w, s in zip(weights, self.seq)], axis=0) @ pay

    def could_gain(self, weights):
        """Per player: the best answer to the others, compared with the own plan."""
        gains = [self.gains(weights, i) for i in range(len(self.players))]
        return np.array([max(p.values(g)[0] - w @ g, 0.0) for p, g, w in zip(self.players, gains, weights)])


def cfr(tree: GameTree, rounds: int = 2000, tol: float = 1e-4) -> dict:
    """Play the tree against itself for ``rounds`` rounds, or until all players together could gain
    less than ``tol`` by switching to their best answers (checked about 40 times on the way).

      * ``plan``, ``payoffs``: the average play so far, later rounds counting more, at the check
        where ``gap`` was smallest. That is not always the last one;
      * ``could_gain``: how much each player could still gain against it, and ``gap``, the sum.
        0 would be an exact Nash equilibrium. ``proof`` says the same in the form all solvers share;
      * ``rounds``: how many were played in all;
      * ``converges``: True if the gap is sure to shrink toward 0 with more rounds, that is for
        two players whose payoffs always add up to the same number;
      * ``joint``: only if ``converges`` is False and ``gap`` stayed above ``tol``. The average of what
        is played *together* when all learn at the same time, with its ``payoffs`` and its ``gap`` to
        a coarse correlated equilibrium. That gap shrinks toward 0 in every game. It is about
        ignoring the advice from the start; ``learn_mediator`` also covers changing one's mind later.

    The whole tree is solved at once, so there is no promise about play after mistakes."""
    if not isinstance(rounds, (int, np.integer)) or isinstance(rounds, bool) or rounds < 1:
        raise ValueError(f"rounds must be a whole number above 0, got {rounds!r}")
    if not (isinstance(tol, (int, float)) and tol >= 0):
        raise ValueError(f"tol must be 0 or more, got {tol!r}")
    game = _Ends(tree)
    sums = game.U.sum(axis=1)
    converges = tree.n == 2 and bool(np.ptp(sums) <= 1e-9 * max(1.0, float(np.abs(game.U).max())))
    r = _learn(game, rounds, tol)
    P, x = game.players, r["weights"]
    plan = {}
    for p, w in zip(P, x):
        sigma = p.share(np.r_[0.0, w[1:]])
        plan.update({q: sigma[a:a + n] for q, a, n, b in zip(p.infos, p.first, p.n, p.before) if w[b] > 1e-9})
    out = {"plan": _said(tree, plan), "payoffs": _named(tree, game.payoffs(x, tree.material[game.ends]))}
    if not np.array_equal(tree.U, tree.material):
        out["adjusted_payoffs"] = _named(tree, game.payoffs(x, game.U))
    gap, joint = float(r["could_gain"].sum()), {}
    if gap > tol and not converges:
        together = _learn(game, rounds, tol, in_turn=False)
        joint = {"joint": {"payoffs": _named(tree, together["joint_payoffs"]), "gap": float(sum(together["joint_could"])),
                           "proof": _proof(tree, "coarse correlated", together["joint_could"])}}
    return {**out, "could_gain": _named(tree, r["could_gain"]), "gap": gap,
            "proof": _proof(tree, "Nash", r["could_gain"]), "converges": converges,
            "rounds": r["rounds"], **joint, **({"notes": tree.notes} if tree.notes else {})}


def _learn(game: _Ends, rounds: int, tol: float, in_turn: bool = True) -> dict:
    """Regrets never go below 0, as in CFR+ (Tammelin 2014), and round t counts t * t in the
    average, as in Discounted CFR (Brown and Sandholm 2019). Updating players in
    turn gets there much faster, but theory backs it only for two-player zero-sum games; the
    promise about joint play needs everybody to update at the same time."""
    P = game.players
    regret, total, heard = ([np.zeros(p.size) for p in P] for _ in range(3))
    sigma = [p.share(r) for p, r in zip(P, regret)]
    x = [p.weights(s) for p, s in zip(P, sigma)]
    earned, best, checks = np.zeros(len(P)), None, set(np.unique(np.geomspace(1, rounds, 40).astype(int)))
    for t in range(1, rounds + 1):
        before = list(x)
        for i, p in enumerate(P):
            now = game.gains(before, i)
            heard[i] += t * t * now                              # what i's moves would have brought against the others' joint play
            earned[i] += t * t * (before[i] @ now)
            total[i] += t * t * before[i]
            if in_turn and i:
                now = game.gains(x, i)
            _, worth = p.values(now, sigma[i])
            if len(p.n):
                worth[1:] -= np.repeat(np.add.reduceat(worth[1:] * sigma[i][1:], p.first - 1), p.n)
            worth[0] = 0
            regret[i] = np.maximum(regret[i] + worth, 0)
            sigma[i] = p.share(regret[i])
            x[i] = p.weights(sigma[i])
        if t in checks:
            mean = [w / w[0] for w in total]
            could = game.could_gain(mean)
            if best is None or could.sum() < best[0].sum():
                best = could, mean
            if in_turn and could.sum() <= tol:
                break
    weight = total[0][0]
    joint = [max(p.values(h)[0] - e, 0.0) / weight for p, h, e in zip(P, heard, earned)]
    return {"could_gain": best[0], "weights": best[1], "rounds": t, "joint_payoffs": earned / weight, "joint_could": joint}
