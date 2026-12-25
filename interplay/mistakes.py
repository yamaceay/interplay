"""Good play after mistakes: the trembling hand (Selten 1975).

``subgame_perfect`` and ``solve_zero_sum`` leave a gap where moves are hidden. A plan can be
careless, or even an empty threat, in situations that nobody is supposed to reach. Here every
action happens with a small probability ``slip``, by mistake. So every situation is reached,
and everybody has to do well in each of them.

By default players expect slips from everybody, including their own later ones (Selten's
extensive-form perfection). So somebody may avoid a good move for fear of spoiling it later.
With ``own_slips=False`` they trust their own later moves and expect slips from the other
player only (quasi-perfect equilibrium, van Damme 1984).

The method is the sequence form with a floor: under every action (Farina and Gatti 2017), or,
without own slips, under the weight of every sequence, ``slip ** number of moves`` (Miltersen
and Sørensen 2010). A linear program solves zero-sum trees, Lemke's algorithm others. The proof is
``worst_regret``: the most that changing one action would bring in any single situation, once
the player is there. The usual gap would not do, because it hardly notices rare situations.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, identity, vstack

from .counterfactual import _Ends
from .proof import _proof
from .sequence import MAX_LEMKE, NotSolved, NotZeroSum, _check_zero_sum, _flow, _lemke, _optimal, _Part
from .traits import _named
from .tree import GameTree, _said

# a gap without slips above this share of the players' typical swing gets a note. The payoff range would
# miss games such as poker, where most pots are small; it steps in if the plan leaves nothing to chance
COARSE, COARSE_SHARE = 0.003, 0.001


def trembling_hand(tree: GameTree, slip: float = 0.001, own_slips: bool = True) -> dict:
    """Equilibria of a 2-player tree in which every action also happens by mistake, with
    probability ``slip`` each time.

    Each of the ``equilibria`` has the ``plan`` (what players mean to do, in *every* situation), the
    ``payoffs`` if nobody happens to slip, the ``gap`` (what both together could gain by deviating
    if nobody ever slipped; it goes to 0 with ``slip``) and ``worst_regret``, which is 0 up to
    rounding. For zero-sum and for large trees there is one equilibrium, for others there may be
    several, and more may exist.

    ``own_slips=False``: players trust their own later moves, and only expect slips from the
    other player (quasi-perfect equilibrium). Then ``slip`` is how often a move happens by
    mistake where the player came by mistakes only; elsewhere it is less. In deep trees the
    numbers get hard sooner: Leduc poker works down to about 0.002.

    ``worst_regret`` near 0 says that the plan is right *for this* ``slip``. Whether it is also
    close to an equilibrium without mistakes is what ``gap`` says, and ``gap_share``, the same as a
    share of the payoff range. ``notes`` warn if ``slip`` is too large for that: if ``gap`` is more
    than 0.3% of the typical swing (standard deviation) of what players get under the plan, or,
    if that always leads to the same payoffs, more than 0.1% of the payoff range.

    Empty threats don't survive this, even where moves are hidden. The smaller ``slip``, the
    closer to play without mistakes, but the harder the numbers: if they get too hard, this
    raises an error instead of returning a doubtful plan."""
    return _trembling(tree, slip, MAX_LEMKE, own_slips)


def _trembling(tree, slip, max_rows, own_slips=True) -> dict:
    if tree.n != 2:
        raise ValueError(f"trembling_hand needs exactly 2 players, got {tree.n}")
    most = max((len(x.actions) for x in tree.infos), default=1)
    if isinstance(slip, bool) or not isinstance(slip, (int, float, np.number)) or not 0 < slip < 1 / most:
        raise ValueError(f"slip must be above 0 and below 1/{most} (some situation has {most} actions), got {slip!r}")
    if not isinstance(own_slips, (bool, np.bool_)):
        raise ValueError(f"own_slips must be True or False, got {own_slips!r}")
    part = (_Slippery if own_slips else _Trusting)(tree, float(slip))
    try:
        found = [part.optimal()]
    except (NotZeroSum, RuntimeError) as why:
        try:
            if not isinstance(why, NotZeroSum) and not own_slips and part.rows_needed > 200:
                raise NotSolved(str(why))                           # Lemke is slow here and even less accurate
            found = _lemke(part, max_rows=max_rows)
        except NotSolved as e:
            raise ValueError(f"no reliable plan for slip = {slip:g}; a larger slip may work ({e})") from None
    equilibria = [{"plan": _said(tree, plan), **part.without_slips(plan), "worst_regret": worst,
                    "proof": _proof(tree, "extensive-form perfect" if own_slips else "quasi-perfect", part.regrets(plan)[1])}
                   for _, plan, worst in found]
    notes = tree.notes
    coarse = [(e["gap"], e["gap_share"], swing) for e, (_, plan, _) in zip(equilibria, found)
              if e["gap"] > (COARSE * swing if (swing := part.swing(plan)) else COARSE_SHARE * part.spread)]
    if coarse:
        gap, share, swing = max(coarse)
        notes.append(f"slip = {slip:g} is large for this tree: if nobody slipped, both together could gain up to {gap:.3g} by "
                     f"deviating. That is {share:.2%} of the payoff range"
                     + (f" and {gap / swing:.1%} of the typical swing (standard deviation) of what players get" if swing else "")
                     + ". A smaller slip brings the plan closer to an equilibrium without mistakes")
    return {"slip": float(slip), "own_slips": bool(own_slips), "equilibria": equilibria, **({"notes": notes} if notes else {})}


class _Slippery(_Part):
    """The sequence form in terms of what players *mean* to do: real weights = mix @ meant weights."""
    def __init__(self, tree: GameTree, slip: float):
        super().__init__(tree)
        self.tree, self.slip, self.ends = tree, slip, _Ends(tree)
        self.mix = [self._mix(part, m, slip) for part, m in zip(self.parts, self.size)]
        self.flows = [(f @ r).tocsr() for f, r in zip(self.flows, self.mix)]

    def optimal(self):
        return _optimal(self)

    def matrix(self, pay):
        return (self.mix[0].T @ super().matrix(pay) @ self.mix[1]).tocsr()

    def solution(self, x, y):
        """(expected value for every player, {situation: what is meant}, worst regret)."""
        plan = {}
        for part, meant in zip(self.parts, (x, y)):
            for q, s, n, _ in part:
                w = np.maximum(meant[s:s + n], 0.0)
                w = np.where(w > 1e-9 * w.sum(), w, 0.0)
                plan[q] = w / w.sum() if w.sum() > 0 else np.full(n, 1 / n)
        return self.judge(plan)

    def judge(self, plan):
        x, regrets = self.regrets(plan)
        return self.ends.payoffs(x, self.ends.U), plan, max(regrets)

    def regrets(self, plan):
        """(weights of what happens, per player: the most to gain in a single situation, once there)"""
        ends, meant = self.ends, self._sigma(plan, 0.0)
        x, later = self._really(plan)
        worst = [0.0, 0.0]
        for i, p in enumerate(ends.players):
            if not len(p.n):
                continue
            worth, reach = p.values(ends.gains(x, i), later[i])[1], p.values(ends.gains(x, i, np.ones(len(ends.U))), meant[i])[1]
            best = np.maximum.reduceat(worth[1:], p.first - 1) - np.add.reduceat((worth * meant[i])[1:], p.first - 1)
            worst[i] = max(0.0, float((best / reach[p.first]).max()))
        return x, worst

    def _really(self, plan):
        """What happens, slips included: weights, and how players expect themselves to go on."""
        real = self._sigma(plan, self.slip)
        return [p.weights(s) for p, s in zip(self.ends.players, real)], real

    def _sigma(self, plan, slip):
        out = []
        for p in self.ends.players:
            s = np.ones(p.size)
            for q, a, n in zip(p.infos, p.first, p.n):
                s[a:a + n] = slip + (1 - n * slip) * plan[q]
            out.append(s)
        return out

    def without_slips(self, plan):
        ends, tree = self.ends, self.tree
        x = [p.weights(s) for p, s in zip(ends.players, self._sigma(plan, 0.0))]
        out = {"payoffs": _named(tree, ends.payoffs(x, tree.material[ends.ends]))}
        if not np.array_equal(tree.U, tree.material):
            out["adjusted_payoffs"] = _named(tree, ends.payoffs(x, ends.U))
        gap = float(ends.could_gain(x).sum())
        return {**out, "gap": gap, "gap_share": gap / self.spread if self.spread else 0.0}

    @property
    def spread(self):
        return float(np.ptp(self.ends.U, axis=0).max())

    def swing(self, plan):
        """Standard deviation of what a player gets if nobody slips; the larger one of the two."""
        ends = self.ends
        x = [p.weights(s) for p, s in zip(ends.players, self._sigma(plan, 0.0))]
        out = float(np.sqrt(max(ends.payoffs(x, (ends.U[:, i] - ends.payoffs(x, ends.U[:, i])) ** 2) for i in (0, 1))))
        return out if out > 1e-9 * self.spread else 0.0

    @staticmethod
    def _mix(part, size, slip):
        """A move really happens if it is meant, or by a slip after the move before it really happened."""
        rows, cols, vals, chain = [0], [0], [1.0], {0: [(0, 1.0)]}
        for _, s, n, last in part:
            inherited = [(c, slip * v) for c, v in chain[last]]
            for k in range(s, s + n):
                chain[k] = [(k, 1.0), *inherited]
                rows += [k] * len(chain[k])
                cols += [c for c, _ in chain[k]]
                vals += [v for _, v in chain[k]]
        return coo_matrix((vals, (rows, cols)), shape=(size, size)).tocsr()


class _Trusting(_Slippery):
    """Without own slips: a sequence of k moves has a weight of at least slip ** k."""
    @staticmethod
    def _floor(part, size, slip):
        floor = np.ones(size)
        for _, s, n, last in part:
            floor[s:s + n] = slip * floor[last]
        return floor

    @classmethod
    def _mix(cls, part, size, slip):
        floor = cls._floor(part, size, slip)
        # real = meant + floor; "no move yet" always has weight 1, so its column can add the floor
        k = np.arange(size)
        return coo_matrix((np.r_[np.ones(size), floor[1:]], (np.r_[k, k[1:]], np.r_[k, 0 * k[1:]])), shape=(size, size)).tocsr()

    def optimal(self):
        """The same linear program as ``_optimal``, for tiny floors. They stay out of the matrix, where
        the solver ignores entries below 1e-9. And what the solver's tolerance leaves over is
        magnified and solved again (iterative refinement: Gleixner, Steffy and Wolter 2016)."""
        _check_zero_sum(self)
        A = _Part.matrix(self, self.pay[:, 0])
        E, F = (_flow(p, size) for p, size in zip(self.parts, self.size))
        fx, fy = (np.r_[0.0, self._floor(p, size, self.slip)[1:]] for p, size in zip(self.parts, self.size))
        (m, n), k = self.size, F.shape[0]
        # unknown: z = (what x means, v, slack). F' v + slack = A' (x + fx), E (x + fx) = (1, 0, ...)
        K = vstack([hstack([-A.T, F.T, identity(n)]), hstack([E, csr_matrix((E.shape[0], k + n))])], format="csr")
        b = np.r_[A.T @ fx, np.eye(E.shape[0])[0] - E @ fx]
        cost = np.r_[-(A @ fy), F @ fy - np.eye(k)[0], np.zeros(n)]
        free = np.r_[np.zeros(m, bool), np.ones(k, bool), np.zeros(n, bool)]
        z, w, zoom, best = np.zeros(m + k + n), np.zeros(K.shape[0]), 1.0, None
        for _ in range(4):
            r = linprog(zoom * (cost - K.T @ w), A_eq=K, b_eq=zoom * (b - K @ z), method="highs",
                        bounds=np.c_[np.where(free, -np.inf, -zoom * z), np.full(len(z), np.inf)],
                        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
            if r.status != 0:
                break
            z, w, zoom = z + r.x / zoom, w + r.eqlin.marginals / zoom, zoom * 1e4
            out = self.solution(z[:m], -w[:n])
            if best is None or out[2] < best[2]:
                best = out
            if best[2] <= 1e-9 * self.scale:
                break
        if best is None or best[2] > 1e-6 * self.scale:
            raise RuntimeError("the linear program is not accurate enough")
        return best

    def _really(self, plan):
        out = []
        for p, meant in zip(self.ends.players, self._sigma(plan, 0.0)):
            x, floor, n = np.ones(p.size), np.ones(p.size), np.r_[0, np.repeat(p.n, p.n)]
            for _, s in p.levels:
                floor[s] = self.slip * floor[p.up[s]]
                x[s] = floor[s] + meant[s] * (x[p.up[s]] - n[s] * floor[s])
            out.append(x)
        return out, [None] * len(out)                             # None: the best they can do
