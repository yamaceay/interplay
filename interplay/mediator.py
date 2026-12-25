"""Game trees with a mediator: extensive-form correlated equilibrium (von Stengel and Forges 2008).

A mediator draws a plan for everybody in secret. Whenever players have to move, they are told
what the plan says for that situation, and nothing more. They may disobey, but then get no more
advice for the rest of the game. It is an equilibrium if obeying is always best.

The proof is ``gap``: the most a player could gain by obeying until some *trigger* (a certain
advice in a certain situation) and going on in the best possible way from there.

  * ``mediator``: the best such equilibrium, by linear programming over all joint plans. Exact,
    but only for small trees. With luck in the tree, finding the best one is NP-hard.
  * ``learn_mediator``: some approximate one, for large trees and any number of players.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

from .counterfactual import _Ends
from .proof import _proof
from .traits import _named
from .tree import GameTree, _table

MAX_JOINT = 20_000        # joint plans in the exact linear program
MAX_ENTRIES = 20_000_000  # and size of its matrix
MANY = 100                # longer lists of outcomes are left out


class _Triggers:
    """One player's triggers, padded to rectangles. ``own[q, a, b]`` belongs to "told a in situation q,
    does b there"; ``later[r, b]`` to "was told ``told[r]`` earlier, is now in ``at[r]`` and does b"."""
    def __init__(self, p):
        self.p, Q = p, len(p.n)
        self.wide = A = int(p.n.max()) if Q else 1
        self.ok = np.arange(A) < p.n[:, None] if Q else np.zeros((0, 1), bool)
        self.seq = np.where(self.ok, p.first[:, None] + np.arange(A), 0) if Q else np.zeros((0, 1), int)
        home = np.r_[-1, np.repeat(np.arange(Q), p.n)].astype(int)
        self.home = home
        up = home[p.before] if Q else np.zeros(0, int)            # the player's situation before this one
        at, told, row = [], [], {}
        for q in range(Q):
            j = up[q]
            while j >= 0:
                for c in range(p.first[j], p.first[j] + p.n[j]):
                    row[q, c] = len(at)
                    at.append(q), told.append(c)
                j = up[j]
        self.at, self.told = np.array(at, int), np.array(told, int)
        self.levels = [(s, np.flatnonzero((self.at >= s.start) & (self.at < s.stop))) for s, _ in p.levels] if Q else []
        # where the worth of a later situation goes: into ``own`` or ``later`` of the one before, both flattened
        last = p.before[self.at] if at else np.zeros(0, int)
        self.into = np.array([(j * A + c - p.first[j]) * A + b - p.first[j] if home[c] == j else Q * A * A + row[j, c] * A + b - p.first[j]
                              for c, b, j in zip(self.told, last, home[last])], int)

    def zeros(self):
        Q, A = self.ok.shape
        return [np.zeros((Q, A, A)), np.zeros((len(self.at), A)), np.zeros(self.p.size)]

    def gains(self, own, later, obeyed):
        """Per sequence: what the best way to go on brings after being told so, minus obeying."""
        Q, A = self.ok.shape
        worth = np.r_[np.where(self.ok[:, None, :], own, -np.inf).ravel(), np.where(self.ok[self.at], later, -np.inf).ravel()]
        for _, rows in self.levels[::-1]:
            best = worth[Q * A * A + rows[:, None] * A + np.arange(A)].max(1)
            np.add.at(worth, self.into[rows], best)
        out = np.full(self.p.size, -np.inf)
        out[self.seq[self.ok]] = worth[:Q * A * A].reshape(Q, A, A).max(2)[self.ok] - obeyed[self.seq[self.ok]]
        return out


def _verdict(tree, triggers, gains) -> dict:
    could, weak = [max(float(g.max()), 0.0) for g in gains], None
    out = {"could_gain": _named(tree, could), "gap": max(could, default=0.0)}
    if out["gap"] > 1e-7 * max(1.0, float(np.abs(tree.U).max())):
        i = int(np.argmax(could))
        s, p = int(gains[i].argmax()), triggers[i].p
        q = triggers[i].home[s]
        info = tree.infos[p.infos[q]]
        weak = out["weak_point"] = {"player": tree.players[i], "at": info.name, "told": info.actions[s - p.first[q]], "could_gain": could[i]}
    return {**out, "proof": _proof(tree, "extensive-form correlated", could, weak)}


def _results(tree, game, reach) -> dict:
    out = {"payoffs": _named(tree, reach @ tree.material[game.ends])}
    if not np.array_equal(tree.U, tree.material):
        out["adjusted_payoffs"] = _named(tree, reach @ game.U)
    seen = np.flatnonzero(reach > 1e-9)
    if len(seen) <= MANY:
        out["outcomes"] = [{"path": list(tree.nodes[game.ends[z]].path), "prob": float(reach[z]),
                            "payoffs": _named(tree, tree.material[game.ends[z]])} for z in seen]
    return out


# ------------------------------------------------------------------- exact
def mediator(tree: GameTree, objective="welfare") -> dict:
    """The best a mediator can do if obeying must always be best: an extensive-form correlated
    equilibrium with the highest ``objective``: "welfare" (sum of payoffs), "egalitarian" (the payoff
    of whoever gets least) or a list of weights, one per player.

      * ``advice``: the joint plans to draw from, each with its ``prob``. Players only ever hear
        the part for the situation they are in;
      * ``payoffs``, ``outcomes``: what happens if all obey;
      * ``gap``: the most anybody could gain by disobeying (0 up to rounding).

    For any number of players, with luck and hidden moves, but only for small trees: at most
    20,000 joint plans. ``learn_mediator`` handles larger ones."""
    try:
        table, plans = _table(tree, 0, {})
    except ValueError as e:
        raise ValueError(f"{e}. learn_mediator finds approximate advice for large trees") from None
    shape, N = table.shape, int(np.prod(table.shape))
    game = _Ends(tree)
    T = [_Triggers(p) for p in game.players]
    lines = sum(t.wide * (t.ok.sum() + len(t.at)) for t in T)
    if N > MAX_JOINT or N * lines > MAX_ENTRIES:
        raise ValueError(f"the tree has {N} joint plans, too many for the exact method (at most {MAX_JOINT}, fewer in deep trees); "
                         "learn_mediator finds approximate advice for large trees")
    egal = isinstance(objective, str) and objective == "egalitarian"
    if egal or (isinstance(objective, str) and objective == "welfare"):
        weights = np.ones(tree.n)
    else:
        try:
            weights = np.asarray(objective, float)
        except (TypeError, ValueError):
            weights = np.empty(0)
        if weights.shape != (tree.n,) or not np.isfinite(weights).all():
            raise ValueError(f"objective must be 'welfare', 'egalitarian' or {tree.n} weights, got {objective!r}")
    # takes[i][s, plan]: does the plan make all the choices of sequence s?
    takes = []
    for p, options in zip(game.players, plans):
        t = np.zeros((p.size, len(options)))
        t[0] = 1
        for k, plan in enumerate(options):
            for q, a in plan.items():
                t[p.start[q] + a, k] = 1
        takes.append(t)

    def spread(i, x):                                             # a player's vector, as a factor for all joint plans
        return x.reshape([-1 if j == i else 1 for j in range(tree.n)])
    reach = [t[s] for t, s in zip(takes, game.seq)]               # end x plan
    blocks, starts, width = [], [], 0
    for i, t in enumerate(T):
        p = t.p
        others = [np.ones((len(game.ends), 1)) if j == i else r for j, r in enumerate(reach)]
        brings = np.zeros((p.size, *[1 if j == i else m for j, m in enumerate(shape)]))
        for z in range(len(game.ends)):                           # per sequence and others' plans
            cell = game.luck[z] * game.U[z, i]
            for j, r in enumerate(others):
                cell = cell * spread(j, r[z])
            brings[game.seq[i][z]] += cell
        # obeying after sequence s: everything the own plan brings at s and below
        below = np.zeros((p.size, *shape))
        for s in range(p.size):
            below[s] = brings[s] * spread(i, takes[i][s])
        for qs, s in p.levels[::-1]:
            for q in range(qs.start, qs.stop):
                below[p.before[q]] += below[p.first[q]:p.first[q] + p.n[q]].sum(0)
        starts.append((brings, below))
        # one unknown per trigger and situation: what going on in the best way is worth
        Q, A = t.ok.shape
        own = np.full((Q, A), -1)
        own[t.ok] = np.arange(t.ok.sum())
        later = t.ok.sum() + np.arange(len(t.at))
        many, rows, mu, V = t.ok.sum() + len(t.at), 0, [], ([], [], [])
        value: dict = {}                                          # cell -> unknowns of the situations it leads to
        for r, cell in enumerate(t.into):
            value.setdefault(int(cell), []).append(int(later[r]))

        def line(coefficients, unknowns):
            nonlocal rows
            mu.append(csr_matrix(coefficients.reshape(1, -1)))
            for v, c in unknowns:
                V[0].append(c), V[1].append(rows), V[2].append(v)
            rows += 1
        for q in range(Q):
            for a in range(p.n[q]):
                told = spread(i, takes[i][p.first[q] + a])
                for b in range(p.n[q]):                           # doing b brings at most this much
                    line(np.broadcast_to(brings[p.first[q] + b] * told, shape),
                         [(own[q, a], -1), *((v, 1) for v in value.get((q * A + a) * A + b, ()))])
                line(-below[p.first[q] + a], [(own[q, a], 1)])     # and obeying is at least as good
        for r, (q, c) in enumerate(zip(t.at, t.told)):
            told = spread(i, takes[i][c])
            for b in range(p.n[q]):
                line(np.broadcast_to(brings[p.first[q] + b] * told, shape),
                     [(later[r], -1), *((v, 1) for v in value.get(Q * A * A + r * A + b, ()))])
        if rows:
            blocks.append((vstack(mu, format="csr"), coo_matrix((V[0], (V[1], V[2])), shape=(rows, many)), width))
        width += many
    U = table.U.reshape(N, tree.n)
    A_ub = [hstack([m, csr_matrix((m.shape[0], w)), v, csr_matrix((m.shape[0], width - w - v.shape[1] + egal))]) for m, v, w in blocks]
    cost = np.r_[np.zeros(N) if egal else -(U @ weights), np.zeros(width), -np.ones(int(egal))]
    if egal:
        A_ub.append(hstack([csr_matrix(-U.T), csr_matrix((tree.n, width)), csr_matrix(np.ones((tree.n, 1)))]))
    r = linprog(cost, A_ub=vstack(A_ub, format="csr") if A_ub else None, b_ub=np.zeros(sum(a.shape[0] for a in A_ub)) if A_ub else None,
                A_eq=csr_matrix(np.r_[np.ones(N), np.zeros(width + egal)][None]), b_eq=[1.0],
                bounds=[(0, None)] * N + [(None, None)] * (width + egal), method="highs")
    if r.status != 0:
        raise RuntimeError(f"the linear program failed: {r.message}")
    mu = np.where(r.x[:N] > 1e-10, r.x[:N], 0.0)
    mu = (mu / mu.sum()).reshape(shape)
    gains, axes = [], list(range(tree.n))
    for i, (t, (brings, below)) in enumerate(zip(T, starts)):     # check the result itself, not the solver's word
        own, later, _ = t.zeros()
        joint = np.moveaxis(mu, i, 0).reshape(shape[i], -1)
        side = np.moveaxis(brings, i + 1, 1).reshape(t.p.size, -1)
        both = (takes[i] @ joint) @ side.T                        # [told, does]
        for q in range(len(t.p.n)):
            s = slice(t.p.first[q], t.p.first[q] + t.p.n[q])
            own[q, :t.p.n[q], :t.p.n[q]] = both[s, s]
        if len(t.at):
            later = np.where(t.ok[t.at], both[t.told[:, None], t.seq[t.at]], 0.0)
        gains.append(t.gains(own, later, np.tensordot(below, mu, (np.array(axes) + 1, axes))))
    ends = np.array([game.luck[z] * _along(mu, [x[z] for x in reach]) for z in range(len(game.ends))])
    advice = [{"prob": float(mu[c]), "plan": _advice(tree, [options[k] for options, k in zip(plans, c)])}
              for c in sorted(zip(*np.nonzero(mu)), key=lambda c: -mu[c])]
    out = {**_results(tree, game, ends), "advice": advice, **_verdict(tree, T, gains)}
    if out["gap"] > 1e-6 * max(1.0, float(np.abs(tree.U).max())):
        raise RuntimeError(f"the solution is not accurate enough: gap {out['gap']:g}")
    return {**out, **({"notes": tree.notes} if tree.notes else {})}


def _along(mu, vectors):
    for v in vectors:
        mu = np.tensordot(v, mu, (0, 0))
    return float(mu)


def _advice(tree, chosen) -> dict:
    return {who: {tree.infos[q].name: tree.infos[q].actions[a] for q, a in sorted(plan.items())} for who, plan in zip(tree.players, chosen)}


# ---------------------------------------------------------------- learning
def learn_mediator(tree: GameTree, rounds: int = 2000, tol: float = 1e-4, draws: int = 0, seed: int = 0) -> dict:
    """Learn a mediator's advice by playing the tree against itself, for up to ``rounds`` rounds or
    until nobody could gain more than ``tol`` by disobeying. For any number of players, with luck
    and hidden moves, also in large trees. Which equilibrium it finds is left open; ``mediator`` finds
    the best one in small trees.

    The mediator picks one of the rounds in secret and gives the advice that players followed in it.
      * ``payoffs``, ``outcomes`` (unless there are more than 100): what happens if all obey;
      * ``gap``: the most anybody could gain by disobeying from some point on. This is the proof: it
        shrinks toward 0 in every game, and 0 would be exact. It counts how rarely a point is
        reached, so advice in rare situations can be worse;
      * ``could_gain``: the same per player, and ``weak_point``: where;
      * ``examples``: ``draws`` joint plans, drawn as the mediator would.

    Every player keeps regrets per situation: for what they were told there, and for what they would
    do there had they disobeyed earlier. Each round's play is a fixed point at which these cannot
    all grow (as in Morrill et al. 2021, and close to Celli et al. 2020, but without sampling)."""
    for name, x, least in (("rounds", rounds, 1), ("draws", draws, 0)):
        if not isinstance(x, (int, np.integer)) or isinstance(x, bool) or x < least:
            raise ValueError(f"{name} must be a whole number, at least {least}, got {x!r}")
    if not (isinstance(tol, (int, float)) and tol >= 0):
        raise ValueError(f"tol must be 0 or more, got {tol!r}")
    game = _Ends(tree)
    r = _learn(game, rounds, tol, draws, seed)
    out = {**_results(tree, game, r["reach"]), **_verdict(tree, r["triggers"], r["gains"]), "rounds": r["rounds"]}
    if draws:
        out["examples"] = [_advice(tree, plan) for plan in r["examples"]]
    return {**out, **({"notes": tree.notes} if tree.notes else {})}


POWERS = 0, 1, 2          # round t counts t ** power: three averages of the same play, each with the guarantee


def _learn(game, rounds, tol, draws=0, seed=0, watch=None) -> dict:
    T = [_Triggers(p) for p in game.players]
    regret = [t.zeros()[:2] for t in T]
    total = [[t.zeros() for t in T] for _ in POWERS]
    reach, count = [np.zeros(len(game.ends)) for _ in POWERS], np.zeros(len(POWERS))
    rng, drawn = np.random.default_rng(seed), [[None] * draws for _ in POWERS]
    checks = set(np.unique(np.geomspace(1, rounds, 40).astype(int)))
    for now in range(1, rounds + 1):
        play = [_fixed_point(t, *r) for t, r in zip(T, regret)]
        if watch:
            watch([sigma for _, sigma in play])
        x = [w for w, _ in play]
        weight = float(now) ** np.array(POWERS)
        count += weight
        ends = game.luck * np.prod([w[s] for w, s in zip(x, game.seq)], axis=0)
        for k, w in enumerate(weight):
            reach[k] += w * ends
            for d in np.flatnonzero(rng.random(draws) < w / count[k]):  # keeps each draw fair among all rounds so far
                drawn[k][d] = [_draw(t.p, sigma, rng) for t, (_, sigma) in zip(T, play)]
        for i, (t, (w, sigma)) in enumerate(zip(T, play)):
            if not len(t.p.n):
                continue
            direct = game.gains(x, i)
            worth = t.p.values(direct, sigma)[1]
            told = np.where(t.ok, w[t.seq], 0.0)[:, :, None]      # how often the advice is given at all
            before = w[t.told][:, None]
            v = np.where(t.ok, worth[t.seq], 0.0)
            mean = (v * np.where(t.ok, sigma[t.seq], 0.0)).sum(1)
            own, later = regret[i]
            np.maximum(own + told * (v[:, None, :] - v[:, :, None]) * t.ok[:, None, :], 0, out=own)
            np.maximum(later + before * (v - mean[:, None])[t.at] * t.ok[t.at], 0, out=later)
            here = np.where(t.ok, direct[t.seq], 0.0)
            new = told * here[:, None, :], before * here[t.at], w * worth
            for k, c in enumerate(weight):
                for a, b in zip(total[k][i], new):
                    a += c * b
        if now in checks:
            gains = [[t.gains(*(a / count[k] for a in total[k][i])) for i, t in enumerate(T)] for k in range(len(POWERS))]
            gaps = [max(max(float(g.max()), 0.0) for g in some) for some in gains]
            if min(gaps) <= tol:
                break
    k = int(np.argmin(gaps))
    return {"triggers": T, "gains": gains[k], "reach": reach[k] / count[k], "rounds": now, "examples": drawn[k], "power": POWERS[k]}


def _fixed_point(t: _Triggers, own, later):
    """(weights, probabilities) such that switching as the regrets suggest changes nothing."""
    p = t.p
    x, sigma, A = np.ones(p.size), np.ones(p.size), np.arange(t.wide)
    for s, rows in t.levels:
        ok = t.ok[s]
        push = np.zeros(ok.shape)                                 # from triggers further up: whatever the advice, do b
        np.add.at(push, t.at[rows] - s.start, x[t.told[rows]][:, None] * later[rows])
        flow = (own[s] * x[p.before[s]][:, None, None] + push[:, None, :]) * ok[:, :, None]
        top = flow.max((1, 2), keepdims=True)
        flow = flow / np.where(top > 0, top, 1) + 1e-9 * (ok[:, None, :] & ok[:, :, None])  # the last part makes it unique
        M = np.swapaxes(flow, 1, 2).copy()
        M[:, A, A] -= flow.sum(2) + ~ok
        M[:, 0, :] = ok                                           # one equation is redundant: probabilities sum to 1
        y = np.maximum(np.linalg.solve(M, np.eye(t.wide)[:, :1])[..., 0], 0) * ok
        y /= y.sum(1, keepdims=True)
        sigma[t.seq[s][ok]] = y[ok]
        x[t.seq[s][ok]] = (y * x[p.before[s]][:, None])[ok]
    return x, sigma


def _draw(p, sigma, rng) -> dict:
    """A pure plan: an action for every situation that its own choices can lead to."""
    plan, taken = {}, {0}
    for q, first, n, before in zip(p.infos, p.first, p.n, p.before):
        if before in taken:
            a = int(rng.choice(n, p=sigma[first:first + n] / sigma[first:first + n].sum()))
            plan[q] = a
            taken.add(first + a)
    return plan
