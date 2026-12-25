"""Game trees whose payoffs are only known as ranges, ``[low, high]``.

Two questions, both answered for *every* payoff in the ranges at once:

  * Is this equilibrium ``robust``? (``subgame_perfect`` says so for each one it finds.) Payoffs
    at ends that a plan and a deviation both reach cancel out, so the worst case is exact, and one
    pass over the tree finds it. Works with hidden moves too.
  * ``possible_play``: which moves can be best at all, and which certainly are? Only if nothing
    is hidden. Passing plain ranges upward would be wrong: what one player gets depends on what
    another wants. So every end keeps its own ranges, and each choice on the way up raises their
    lower limits to what the mover can get elsewhere. That is exact.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .proof import _proof
from .traits import _named
from .tree import CHANCE, END, GameTree, _own_games

MAX_BOXES = 5_000      # combinations of what may happen after luck, before possible_play becomes approximate
MAX_QUESTIONS = 20


# ------------------------------------------------------------- given plans
def _robustness(tree: GameTree, plans: list) -> list[dict]:
    """For each plan: does it stay subgame perfect for all payoffs in the ranges? If not, who could
    gain most, and where?"""
    tol = 1e-7 * max(1.0, float(np.abs(tree.U_low).max()), float(np.abs(tree.U_high).max()))
    most, where, got = _largest_gains(tree, plans, tree.U_low, tree.U_high, tree.material_low, tree.material_high)
    return [{"payoff_ranges": {p: [float(a), float(b)] for p, a, b in zip(tree.players, *worth)}, "robust": bool(m.max() <= tol),
             **({"weak_point": _where(tree, m, w)} if m.max() > tol else {})} for m, w, worth in zip(most, where, got)]


def _proofs(tree: GameTree, plans: list) -> list[dict]:
    """Subgame perfection of each plan at the payoffs as they are (midpoints, if they are ranges)."""
    if not plans:
        return []
    most, where, _ = _largest_gains(tree, plans, tree.U, tree.U)
    return [_proof(tree, "subgame perfect", m, _where(tree, m, w)) for m, w in zip(most, where)]


def _where(tree, most, where) -> dict:
    i = int(most.argmax())
    at = " > ".join(tree.nodes[where[i]].path) or "start"
    return {"player": tree.players[i], "at": at, "from": at, "could_gain": float(most[i])}


def _largest_gains(tree: GameTree, plans: list, *ends):
    """(plan x player: the largest gain; the node where that part starts; per plan, what ``ends[2:]``
    are worth at the start). ``ends[0]`` and ``ends[1]`` are the lowest and highest payoffs. One-step
    reasoning is enough: if nobody can gain within any part that is a game of its own while the rest
    goes as planned, nobody can gain at all."""
    P, starts, ends = len(plans), _own_games(tree), np.stack(ends)
    most, where = np.zeros((P, tree.n)), np.zeros((P, tree.n), int)
    worth: dict = {}                                              # node -> what follows is worth: ends x plan x player
    odds: dict = {}                                               # node -> plan x action

    def gains(gain, i, k):
        better = gain > most[:, i]
        most[better, i], where[better, i] = gain[better], k
    for k in range(len(tree.nodes) - 1, -1, -1):
        x = tree.nodes[k]
        if x.player == END:
            worth[k] = ends[:, k][:, None]
            continue
        even = np.full(len(x.children), 1 / len(x.children))      # where a plan says nothing, its own player never gets
        p = odds[k] = np.array([x.probs]) if x.player == CHANCE else np.array([plan.get(x.info, even) for plan in plans])
        worth[k] = sum(p[:, a, None] * worth[c] for a, c in enumerate(x.children))
        if not starts[k]:
            continue
        if all(starts[c] or tree.nodes[c].player == END for c in x.children):
            if x.player >= 0:                                     # as in _part_gains, for a single decision
                low, high = (np.stack([np.broadcast_to(worth[c][b, :, x.player], P) for c in x.children], 1) for b in (0, 1))
                gains(((1 - p) * high + p * low).max(1) - (p * low).sum(1), x.player, k)
            done = x.children
        else:
            for i, gain in _part_gains(tree, k, starts, odds, worth, P):
                gains(gain, i, k)
            done = range(k + 1, x.last + 1)
        for c in done:                                            # nobody needs these any more
            worth.pop(c, None), odds.pop(c, None)
    root = np.broadcast_to(worth[0], (len(ends), P, tree.n))
    return most, where, [root[2:, r] for r in range(P)]


def _part_gains(tree, root, starts, odds, worth, P):
    """[(player, their largest gain per plan)] in the part from ``root`` down to the next games of their own."""
    n, one = tree.n, np.ones(P)
    leaves, infos = [], {}                                        # infos: mover -> their situations in this part
    stack = [(root, one, (one,) * n, (None,) * n)]
    while stack:
        j, luck, own, last = stack.pop()
        y = tree.nodes[j]
        if y.player == END or (starts[j] and j != root):
            leaves.append((worth[j], luck, own, last))
            continue
        i = y.player
        if i != CHANCE:
            infos.setdefault(i, set()).add(y.info)
        for a, c in enumerate(y.children):
            q = odds[j][:, a]
            stack.append((c, luck * q, own, last) if i == CHANCE else
                         (c, luck, (*own[:i], own[i] * q, *own[i + 1:]), (*last[:i], (y.info, a), *last[i + 1:])))
    out = []
    for i in sorted(infos):
        best, now = {None: np.zeros(P)}, np.zeros(P)
        for v, luck, own, last in leaves:
            w = luck * math.prod(own[:i] + own[i + 1:])
            low, high = v[0, :, i], v[1, :, i]
            # a deviation that gets here too shares the plan's part of the payoff, whatever it is
            best[last[i]] = best.get(last[i], 0.0) + w * ((1 - own[i]) * high + own[i] * low)
            now = now + w * own[i] * low
        for q in sorted(infos[i], key=lambda q: -len(tree.infos[q].before)):
            top = np.max([np.broadcast_to(best.get((q, a), 0.0), P) for a in range(len(tree.infos[q].actions))], axis=0)
            before = tree.infos[q].before
            up = before[-1] if before and before[-1][0] in infos[i] else None
            best[up] = best.get(up, 0.0) + top
        out.append((i, best[None] - now))
    return out


# ---------------------------------------------------------------- all plans
def possible_play(tree: GameTree) -> dict:
    """What can happen in a tree whose payoffs are ranges, if everybody plays well (subgame
    perfect) and knows the payoffs, though you don't. Only for trees in which nothing is hidden.

      * ``moves``: per player and situation, the actions that are ``possible``: best for at least
        some payoffs in the ranges; and the ``certain`` one, best for all of them, or None;
      * ``outcomes``: the ends that can be reached, and ``payoffs``: the lowest and highest a player
        can get;
      * ``settled``: True if every situation has a certain action;
      * ``questions``: which payoffs to find out more about, where the best move is open;
      * ``exact``: False if some of this is only an outer limit: there may be a little less than
        listed as possible, and more that is certain. This happens if traits tie the players'
        payoffs together, or after a lot of luck."""
    if not tree.perfect_information:
        raise ValueError("possible_play needs a tree in which nothing is hidden; "
                         "subgame_perfect says for each equilibrium whether it is robust")
    lo, hi = _limits(tree)
    tol = 1e-9 * max(1.0, float(np.abs(lo).max()), float(np.abs(hi).max()))
    exact = not tree.has_ranges or (np.array_equal(lo, tree.material_low) and np.array_equal(hi, tree.material_high))
    sets: dict = {}                                               # node -> (lows, highs, ends of each box)
    moves: dict = {p: {} for p in tree.players}
    settled, asks = True, []
    for k in range(len(tree.nodes) - 1, -1, -1):
        x = tree.nodes[k]
        if x.player == END:
            sets[k] = lo[k:k + 1], hi[k:k + 1], [(k,)]
            continue
        kids = [sets.pop(c) for c in x.children]
        if x.player == CHANCE:
            if math.prod(len(s[2]) for s in kids) > MAX_BOXES:
                exact = False
                kids = [(s[0].min(0)[None], s[1].max(0)[None], [tuple(sorted({e for b in s[2] for e in b}))]) for s in kids]
            L = H = np.zeros((1, tree.n))
            for p, s in zip(x.probs, kids):
                L, H = ((T[:, None] + p * t[None]).reshape(-1, tree.n) for T, t in ((L, s[0]), (H, s[1])))
            sets[k] = L, H, [tuple(e for b in combo for e in b) for combo in itertools.product(*[s[2] for s in kids])]
            continue
        i, m = x.player, len(kids)
        least, most = np.array([s[0][:, i].min() for s in kids]), np.array([s[1][:, i].max() for s in kids])
        L, H, E, possible, certain = [], [], [], [], None
        for a, s in enumerate(kids):
            others = np.arange(m) != a
            need = least[others].max(initial=-np.inf)             # the others can all be as bad as this, but no worse
            fits = s[1][:, i] >= need - tol
            if fits.any():
                possible.append(x.actions[a])
                l = s[0][fits].copy()
                l[:, i] = np.minimum(np.maximum(l[:, i], need), s[1][fits][:, i])
                L.append(l), H.append(s[1][fits]), E.extend(e for e, f in zip(s[2], fits) if f)
            if certain is None and least[a] >= most[others].max(initial=-np.inf) - tol:
                certain = x.actions[a]
        sets[k] = np.concatenate(L), np.concatenate(H), E
        name = tree.infos[x.info].name
        moves[tree.players[i]][name] = {"certain": certain, "possible": possible}
        if certain is None:
            settled = False
            asks.append((k, _questions(tree, k, least, most, possible)))
    L, H, E = sets[0]
    ends = sorted({e for b in E for e in b})
    order = {q.name: r for r, q in enumerate(tree.infos)}
    notes = [tree.note] if tree.note else []
    return {"settled": settled, "moves": {p: dict(sorted(m.items(), key=lambda e: order[e[0]])) for p, m in moves.items()},
            "outcomes": [{"path": list(tree.nodes[e].path), "payoffs": _shown(tree, e)} for e in ends],
            ("payoffs" if np.array_equal(tree.U, tree.material) else "adjusted_payoffs"):
                {p: [float(a), float(b)] for p, a, b in zip(tree.players, L.min(0), H.max(0))},
            "questions": [q for _, some in sorted(asks) for q in some][:MAX_QUESTIONS], "exact": exact, **({"notes": notes} if notes else {})}


def _limits(tree):
    return (tree.U_low, tree.U_high) if tree.has_ranges else (tree.U, tree.U)


def _shown(tree, k):
    if not tree.has_ranges:
        return _named(tree, tree.material[k])
    return {p: float(a) if a == b else [float(a), float(b)] for p, a, b in zip(tree.players, tree.material_low[k], tree.material_high[k])}


def _questions(tree, k, least, most, possible) -> list[str]:
    """One per action whose uncertain worth leaves open what is best here."""
    x, out = tree.nodes[k], []
    for a, name in enumerate(x.actions):
        if name not in possible or least[a] == most[a]:
            continue
        others = np.arange(len(x.actions)) != a
        sure, never = most[others].max(), least[others].max()
        hints = [f"From {sure:g} on it is certainly the best move."] * int(sure <= most[a]) \
            + [f"Below {never:g} it certainly isn't."] * int(least[a] < never)
        out.append(" ".join([f"How good is {name!r} for {tree.players[x.player]} ({tree.infos[x.info].name})? "
                             f"Somewhere from {least[a]:g} to {most[a]:g}.", *hints]))
    return out
