"""Game trees: who moves when, and what they know at that moment.

A payoff table cannot tell a real threat from an empty one, because it hides who moves
first. A tree can. It is written as nested nodes:

    {"players": ["Proposer", "Responder"],
     "root": {"player": "Proposer", "actions": {
         "Fair":   {"payoffs": [5, 5]},
         "Greedy": {"player": "Responder", "actions": {"Accept": {"payoffs": [8, 2]},
                                                       "Refuse": {"payoffs": [0, 0]}}}}}}

  * a decision has a ``player`` and ``actions`` (name -> what follows);
  * luck is ``{"chance": {"High": {"prob": 0.5, "then": node}, ...}}``;
  * an end has ``payoffs``, a list or {player: number}. A number you don't know exactly can be
    a range, ``[low, high]``: see ranges.py.

Hidden information: decisions of one player with the same ``info`` name are
indistinguishable to them, so they must offer the same actions and get the same choice.
Players never forget what they knew or did (perfect recall); other trees are refused.

``subgame_perfect`` keeps only equilibria in which every threat would be carried out. It
works upward: take the smallest parts of the tree that are games of their own, find
their equilibria, put their values in place, repeat. If nobody ever moves without seeing
everything, each part is a single decision and this is backward induction.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np

from .equilibria import nash_2p, pure_nash
from .game import Game
from .spec import SpecError
from .traits import _bounds, _guilt_note, _inequality, _named, _per_player, _theta_matrix

MAX_NODES = 200_000
MAX_DEPTH = 200
MAX_PLANS = 2_000             # per player, within one part of the tree
MAX_CELLS = 200_000
MAX_SOLUTIONS = 200
CHANCE, END = -1, -2


@dataclass
class Node:
    player: int                                  # or CHANCE, or END
    path: tuple[str, ...]                        # actions leading here
    parent: int = -1
    actions: list[str] = field(default_factory=list)
    children: list[int] = field(default_factory=list)
    probs: list[float] = field(default_factory=list)
    info: int = -1                               # index into GameTree.infos
    last: int = -1                               # this node and everything below: ids up to here


@dataclass
class Info:
    """Decisions a player cannot tell apart."""
    name: str
    player: int
    actions: list[str]
    nodes: list[int]
    before: tuple = ()                           # the player's own (info, action) so far


@dataclass
class GameTree:
    """Build with ``load_tree``. ``U[node]`` is what players act on at an end, ``material``
    what they receive there; the two differ after ``with_traits``."""
    players: list[str]
    nodes: list[Node]
    infos: list[Info]
    U: np.ndarray
    material: np.ndarray
    note: str | None = None
    # only if some payoffs are ranges; U and material then hold the midpoints
    U_low: np.ndarray | None = None
    U_high: np.ndarray | None = None
    material_low: np.ndarray | None = None
    material_high: np.ndarray | None = None

    @property
    def has_ranges(self) -> bool:
        return self.U_low is not None

    @property
    def notes(self) -> list[str]:
        """What every solver that works with single numbers has to say about this tree."""
        return [*([self.note] if self.note else []),
                *(["payoffs given as ranges are taken at their midpoints"] if self.has_ranges else [])]

    @property
    def n(self) -> int:
        return len(self.players)

    @property
    def perfect_information(self) -> bool:
        return all(len(i.nodes) == 1 for i in self.infos)

    def with_traits(self, theta=0.0, envy=0.0, guilt=0.0) -> "GameTree":
        """The same tree for players with traits (see traits.py), applied at the ends."""
        T = _theta_matrix(self, theta)
        envy, guilt = _per_player(self, envy, "envy"), _per_player(self, guilt, "guilt")
        behind, ahead = _inequality(self.material)
        U = self.material + self.material @ T.T - envy * behind - guilt * ahead
        low, high = self.material_low, self.material_high
        if self.has_ranges and self.n > 1:
            low, high = _bounds(replace(self, U_low=low, U_high=high), T, envy, guilt)
        return replace(self, U=U, note=_guilt_note(self, guilt), U_low=low, U_high=high)

    def to_game(self) -> Game:
        """The payoff table: a strategy is a plan for every situation the player's own
        choices can lead to. Loses who moves when; luck is averaged out. Ranges stay ranges, but the
        table forgets that several cells can share an end, so it may look less certain than the tree."""
        g, _ = _table(self, 0, {})
        if self.has_ranges:
            g.U_low, g.U_high = (_table(replace(self, U=U), 0, {})[0].U for U in (self.U_low, self.U_high))
        return g

    def to_spec(self) -> dict:
        """The nested form, with the payoffs players act on."""
        out: list[Any] = [None] * len(self.nodes)
        for k in range(len(self.nodes) - 1, -1, -1):
            x = self.nodes[k]
            if x.player == END:
                out[k] = {"payoffs": [float(v) + 0.0 for v in self.U[k]]}
                if self.has_ranges:
                    out[k]["payoffs"] = [v if a == b else [float(a), float(b)]
                                         for v, a, b in zip(out[k]["payoffs"], self.U_low[k], self.U_high[k])]
            elif x.player == CHANCE:
                out[k] = {"chance": {a: {"prob": p, "then": out[c]} for a, p, c in zip(x.actions, x.probs, x.children)}}
            else:
                out[k] = {"player": self.players[x.player], "actions": {a: out[c] for a, c in zip(x.actions, x.children)}}
                if len(self.infos[x.info].nodes) > 1:
                    out[k]["info"] = self.infos[x.info].name
        return {"players": list(self.players), "root": out[0]}


# ------------------------------------------------------------------- reading
def load_tree(spec: Mapping) -> GameTree:
    """Read a tree in the format described at the top of this module."""
    if not isinstance(spec, Mapping) or set(spec) - {"players", "root", "title", "description"} or not {"players", "root"} <= set(spec):
        raise SpecError("a game tree needs 'players' and 'root' (and may have 'title' and 'description')")
    players = spec["players"]
    if not isinstance(players, (list, tuple)) or not players or not all(isinstance(p, str) and p for p in players) \
            or len(set(players)) != len(players):
        raise SpecError("players must be a non-empty list of different names")
    nodes: list[Node] = []
    infos: list[Info] = []
    named: dict[str, int] = {}
    ends: dict[int, list[tuple[float, float]]] = {}
    stack = [(spec["root"], (), -1, {})]
    while stack:                                                  # depth first, so ids below a node are consecutive
        raw, path, parent, own = stack.pop()
        where = " > ".join(path) or "root"
        if len(nodes) >= MAX_NODES or len(path) > MAX_DEPTH:
            raise SpecError(f"the tree is too big: at most {MAX_NODES} nodes and {MAX_DEPTH} moves in a row")
        k = len(nodes)
        if parent >= 0:
            nodes[parent].children.append(k)
        if not isinstance(raw, Mapping):
            raise SpecError(f"{where}: expected an object with 'actions', 'chance' or 'payoffs'")
        if "payoffs" in raw:
            _only(raw, {"payoffs"}, where)
            ends[k] = _payoffs(raw["payoffs"], players, where)
            nodes.append(Node(END, path, parent))
            continue
        moves = raw.get("chance", raw.get("actions"))
        if not isinstance(moves, Mapping) or not moves or not all(isinstance(a, str) and a for a in moves):
            raise SpecError(f"{where}: needs 'payoffs', or a non-empty 'actions' or 'chance' object")
        if "chance" in raw:
            _only(raw, {"chance"}, where)
            probs = []
            for a, b in moves.items():
                if not isinstance(b, Mapping) or set(b) != {"prob", "then"} or not _number(b["prob"]) or b["prob"] <= 0:
                    raise SpecError(f"{where}: chance outcome {a!r} needs 'prob' (above 0) and 'then'")
                probs.append(float(b["prob"]))
            if abs(sum(probs) - 1) > 1e-6:
                raise SpecError(f"{where}: probabilities sum to {sum(probs):g}, not 1")
            nodes.append(Node(CHANCE, path, parent, list(moves), probs=[p / sum(probs) for p in probs]))
            follow = [(b["then"], own) for b in moves.values()]
        else:
            _only(raw, {"player", "actions", "info"}, where)
            if raw.get("player") not in players:
                raise SpecError(f"{where}: 'player' must be one of {list(players)}, got {raw.get('player')!r}")
            i = list(players).index(raw["player"])
            name = raw.get("info")
            if name is not None and (not isinstance(name, str) or not name):
                raise SpecError(f"{where}: 'info' must be a name")
            label = name if name is not None else ("after " + " > ".join(path) if path else "start")
            q = named.get(label)
            if q is None:
                q = named[label] = len(infos)
                infos.append(Info(label, i, list(moves), [], own.get(i, ())))
            info = infos[q]
            if info.nodes and name is None:
                raise SpecError(f"{where}: another decision is already called {label!r}")
            if info.player != i or info.actions != list(moves):
                raise SpecError(f"{where}: decisions with info {label!r} must have the same player and the same actions "
                                "in the same order")
            if info.before != own.get(i, ()):
                raise SpecError(f"{where}: {players[i]} could tell the decisions with info {label!r} apart by "
                                "remembering their own earlier moves (perfect recall is required)")
            info.nodes.append(k)
            nodes.append(Node(i, path, parent, list(moves), info=q))
            follow = [(b, {**own, i: own.get(i, ()) + ((q, a),)}) for a, b in enumerate(moves.values())]
        stack += [(b, (*path, a), k, o) for a, (b, o) in reversed(list(zip(moves, follow)))]
    low, high = np.zeros((2, len(nodes), len(players)))
    for k, v in ends.items():
        low[k], high[k] = zip(*v)
    U = np.where(low == high, low, low / 2 + high / 2)
    for k in range(len(nodes) - 1, -1, -1):
        nodes[k].last = nodes[nodes[k].children[-1]].last if nodes[k].children else k
    ranges = {} if np.array_equal(low, high) else dict(U_low=low, U_high=high, material_low=low.copy(), material_high=high.copy())
    return GameTree(list(players), nodes, infos, U, U.copy(), **ranges)


def _only(raw, allowed, where):
    if set(raw) - allowed:
        raise SpecError(f"{where}: unexpected {sorted(set(raw) - allowed)}; allowed here: {sorted(allowed)}")


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _payoffs(raw, players, where) -> list[tuple[float, float]]:
    if isinstance(raw, Mapping):
        if set(raw) != set(players):
            raise SpecError(f"{where}: payoffs must name exactly the players {list(players)}")
        raw = [raw[p] for p in players]
    if not isinstance(raw, (list, tuple)) or len(raw) != len(players):
        raise SpecError(f"{where}: payoffs must be {len(players)} finite numbers, one per player")
    out = []
    for x in raw:
        pair = x if isinstance(x, (list, tuple)) else (x, x)
        if len(pair) != 2 or not all(map(_number, pair)):
            raise SpecError(f"{where}: payoffs must be {len(players)} finite numbers, one per player; "
                            f"a number you don't know exactly can be a range [low, high], got {x!r}")
        if pair[0] > pair[1]:
            raise SpecError(f"{where}: a range is [low, high], got {list(pair)}")
        out.append((float(pair[0]), float(pair[1])))
    return out


# ------------------------------------------------------------ parts of a tree
def _own_games(tree: GameTree) -> list[bool]:
    """Which nodes start a game of their own: nobody below is unsure whether they are in it."""
    N = len(tree.nodes)
    first, last = np.arange(N), np.arange(N)
    out = [False] * N
    for k in range(N - 1, -1, -1):
        x = tree.nodes[k]
        if x.info >= 0:
            first[k], last[k] = tree.infos[x.info].nodes[0], tree.infos[x.info].nodes[-1]
        for c in x.children:
            first[k], last[k] = min(first[k], first[c]), max(last[k], last[c])
        out[k] = x.player != END and first[k] >= k and last[k] <= x.last
    return out


def _table(tree: GameTree, root: int, values: Mapping[int, np.ndarray]):
    """(Game, plans) for the part of the tree from ``root`` down to the nodes in ``values`` or
    the ends. plans[i] = list of {info: action index}, with only the situations the plan
    itself can lead to."""
    n, leaves, inside = tree.n, [], [{} for _ in range(tree.n)]
    stack = [(root, 1.0, ((),) * n)]
    while stack:
        k, p, own = stack.pop()
        x = tree.nodes[k]
        if k in values or x.player == END:
            leaves.append((p, values.get(k, tree.U[k]), own))
        elif x.player == CHANCE:
            stack += [(c, p * q, own) for c, q in zip(x.children, x.probs) if q > 0]
        else:
            i = x.player
            inside[i].setdefault(x.info, own[i])
            stack += [(c, p, (*own[:i], own[i] + ((x.info, a),), *own[i + 1:])) for a, c in enumerate(x.children)]
    plans = [_plans(tree, inside[i], tree.players[i]) for i in range(n)]
    shape = tuple(map(len, plans))
    if math.prod(shape) > MAX_CELLS:
        raise ValueError(f"the payoff table would have {math.prod(shape)} cells; the limit is {MAX_CELLS}")
    U = np.zeros((*shape, n))
    for p, v, own in leaves:
        fits = [np.array([all(s.get(q) == a for q, a in own[i]) for s in plans[i]]) for i in range(n)]
        U[np.ix_(*map(np.flatnonzero, fits))] += p * np.asarray(v)
    labels = []
    for i in range(n):
        many = len(inside[i]) > 1
        labels.append(["; ".join((f"{tree.infos[q].name}: " if many else "") + tree.infos[q].actions[a]
                                 for q, a in sorted(s.items())) or "(no choice)" for s in plans[i]])
    return Game(U, list(tree.players), labels), plans


def _plans(tree: GameTree, inside: Mapping[int, tuple], who: str) -> list[dict[int, int]]:
    below: dict[Any, list[int]] = {}
    for q, own in inside.items():
        below.setdefault(own[-1] if own else None, []).append(q)
    done: dict[Any, list[dict]] = {}

    def combine(key):
        out = [{}]
        for q in sorted(below.get(key, ())):
            out = [{**s, **t} for s in out for t in done[q]]
            _limit(out)
        return out

    def _limit(plans):
        if len(plans) > MAX_PLANS:
            raise ValueError(f"{who} has more than {MAX_PLANS} plans in one part of the tree; "
                             "it is too big to solve as a table")
    for q in sorted(inside, key=lambda q: -len(inside[q])):       # latest decisions first
        done[q] = [{q: a, **s} for a in range(len(tree.infos[q].actions)) for s in combine((q, a))]
        _limit(done[q])
    return combine(None)


# ---------------------------------------------------------------- equilibria
class _Solver:
    def __init__(self, tree: GameTree, max_support_size: int, max_rows: int | None = None):
        from .sequence import MAX_LEMKE
        self.tree, self.support, self.max_rows = tree, max_support_size, max_rows or MAX_LEMKE
        self.work = 0                                             # in Lemke's algorithm: about rows ** 3 per run
        self.tol = 1e-9 * max(1.0, float(np.abs(tree.U).max()))
        self.truncated, self.notes = False, []
        starts, found = _own_games(tree), {}
        for k in range(len(tree.nodes) - 1, -1, -1):
            if starts[k]:
                found[k] = self._part(k, starts, found)
        self.solutions = found.get(0, [(tree.U[0], {})])          # each: (value, {info: probabilities})

    def _part(self, root, starts, found):
        tree, below, stack = self.tree, [], list(self.tree.nodes[root].children)
        while stack:
            k = stack.pop()
            if starts[k]:
                below.append(k)
            else:
                stack += tree.nodes[k].children
        out = []
        for combo in itertools.product(*[found[k] for k in below]):
            if out and self.work > 2 * self.max_rows ** 3:
                self._note("the search for more equilibria was stopped because it takes too long, so some may be missing")
                return out
            values = {k: v for k, (v, _) in zip(below, combo)}
            rest = {q: x for _, plan in combo for q, x in plan.items()}
            for value, plan in self._equilibria(root, values):
                if len(out) >= MAX_SOLUTIONS:
                    self.truncated = True
                    return out
                out.append((value, {**rest, **plan}))
        return out

    def _equilibria(self, root, values):
        tree, x = self.tree, self.tree.nodes[root]
        if all(c in values or tree.nodes[c].player == END for c in x.children):
            V = np.array([values.get(c, tree.U[c]) for c in x.children])
            if x.player == CHANCE:
                return [(np.array(x.probs) @ V, {})]
            best = np.flatnonzero(V[:, x.player] >= V[:, x.player].max() - self.tol)
            return [(V[a], {x.info: np.eye(len(V))[a]}) for a in best]
        try:
            game, plans = _table(tree, root, values)
        except ValueError:
            some, why = self._sequence_form(root, values)
            if some:
                return some
            if why:
                raise ValueError(why) from None
            raise
        active = [i for i in range(tree.n) if game.shape[i] > 1]
        found = [[np.eye(m)[a] for m, a in zip(game.shape, p)] for p in pure_nash(game)]
        if len(active) == 2:
            i, j = active
            small = Game(game.U[tuple(slice(None) if p in active else 0 for p in range(tree.n))][..., [i, j]])
            mixed = nash_2p(small, self.support)
            if mixed is None:
                some, why = self._sequence_form(root, values) if not found else ([], None)
                if some:
                    return some
                self._note("a part of the tree is too large to look for mixed equilibria, so some may be missing"
                           + (f" ({why})" if why else ""))
            for x_, y_ in mixed or ():
                if max((x_ > 1e-9).sum(), (y_ > 1e-9).sum()) > 1:
                    sigma = [np.ones(1)] * tree.n
                    sigma[i], sigma[j] = x_, y_
                    found.append(sigma)
        elif len(active) > 2:
            self._note("with more than 2 players choosing at once, only pure equilibria are searched, so some may be missing; "
                       "cfr also finds approximate mixed plans")
        return [(game.expected_payoffs(s), self._behavior(plans, s)) for s in found]

    def _sequence_form(self, root, values):
        """(solutions, why there are none) for a part that is too large for a table but has only two
        players in it."""
        from .sequence import NotSolved, NotZeroSum, _lemke, _optimal, _Part
        movers, stack, ends = set(), [root], []
        while stack:
            k = stack.pop()
            x = self.tree.nodes[k]
            if k in values or x.player == END:
                ends.append(values.get(k, self.tree.U[k]))
                continue
            movers |= {x.player} - {CHANCE}
            stack += x.children
        if len(movers) == 1 and self.tree.n > 1:                  # somebody who only watches completes the pair
            movers.add(min(set(range(self.tree.n)) - movers))
        if len(movers) != 2:
            return [], None
        part = _Part(self.tree, root, values, sorted(movers))
        try:
            value, plan, _ = _optimal(part)
        except (NotZeroSum, RuntimeError):
            try:
                some = _lemke(part, max_rows=self.max_rows)
            except NotSolved as e:
                return [], str(e)
            self.work += part.rows_needed ** 3 * (16 if part.rows_needed <= 200 else 1)
            self._note(f"a part of the tree is too large to list every equilibrium; {len(some)} "
                       f"{'was' if len(some) == 1 else 'were'} found (counting those that play out the same way as one), others may be missing")
            return [one[:2] for one in some], None
        self._note("a zero-sum part of the tree is too large to list every equilibrium; "
                   "all of them are worth the same to the two players in it")
        self._bystanders(root, min(movers), movers, np.array(ends))
        return [(value, plan)], None

    def _bystanders(self, root, i, movers, V):
        """Say so if somebody outside a zero-sum part may care which of its solutions is played.
        They don't if their payoffs there are a constant plus a multiple of a mover's."""
        line = np.c_[V[:, i], np.ones(len(V))]
        off = np.abs(V - line @ np.linalg.lstsq(line, V, rcond=None)[0]).max(axis=0)
        care = [p for p in range(self.tree.n) if p not in movers and off[p] > 1e-9 * max(1.0, float(np.abs(V[:, p]).max()))]
        above, k = set(), self.tree.nodes[root].parent
        while k >= 0:
            above.add(self.tree.nodes[k].player)
            k = self.tree.nodes[k].parent
        for p in care:
            who = self.tree.players[p]
            self._note(f"other solutions of that part may give {who} a different payoff"
                       + (f", and {who} moves before it, so equilibria may be missing" if p in above else ""))

    def _note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def _behavior(self, plans, sigma):
        """Mixed plans as probabilities per situation (possible because of perfect recall)."""
        out = {}
        for options, x in zip(plans, sigma):
            weight = {}
            for plan, p in zip(options, x):
                for q, a in plan.items():
                    weight.setdefault(q, np.zeros(len(self.tree.infos[q].actions)))[a] += p
            for q, w in weight.items():
                if w.sum() > 1e-9:
                    w = np.where(w > 1e-9 * w.sum(), w, 0.0)
                    out[q] = w / w.sum()
        return out


def _said(tree: GameTree, plan: Mapping[int, np.ndarray]) -> dict:
    """A plan in words: {player: {situation: action, or {action: probability}}}."""
    said: dict = {p: {} for p in tree.players}
    for q, info in enumerate(tree.infos):
        if q in plan:
            x = plan[q]
            said[tree.players[info.player]][info.name] = info.actions[int(x.argmax())] if x.max() > 1 - 1e-9 else \
                {a: float(p) for a, p in zip(info.actions, x) if p > 0}
    return said


def _describe(tree: GameTree, plan: Mapping[int, np.ndarray]) -> dict:
    ends, gets, acts = [], np.zeros(tree.n), np.zeros(tree.n)
    stack = [(0, 1.0)]
    while stack:
        k, p = stack.pop()
        x = tree.nodes[k]
        if x.player == END:
            ends.append({"path": list(x.path), "prob": p, "payoffs": _named(tree, tree.material[k])})
            gets, acts = gets + p * tree.material[k], acts + p * tree.U[k]
            continue
        probs = x.probs if x.player == CHANCE else plan[x.info]
        stack += [(c, p * float(q)) for c, q in list(zip(x.children, probs))[::-1] if q > 0]
    out = {"plan": _said(tree, plan), "outcomes": ends, "payoffs": _named(tree, gets)}
    if not np.array_equal(tree.U, tree.material):
        out["adjusted_payoffs"] = _named(tree, acts)
    return out


def subgame_perfect(tree: GameTree, max_support_size: int = 14) -> dict:
    """Equilibria without empty threats: everybody would do as planned in every situation
    that starts a game of its own, even in those the plan itself avoids.

    Each of the ``equilibria`` has the ``plan`` (per player and situation: an action, or
    probabilities), the ``outcomes`` it leads to, expected ``payoffs``, and the ``proof`` (see proof.py). A situation that a
    player's own earlier choice rules out may be missing from the plan: any action does there.

    All pure equilibria are found and, where at most two players choose without seeing
    each other's moves, mixed ones too. If such a part is too large for that, at least one is
    found through the sequence form (see sequence.py). If it is zero-sum, all others are worth
    the same to these two, but perhaps not to a third player. ``notes`` says if something was not searched, and
    ``truncated`` is True if ties produce more than 200 solutions.

    If payoffs are ranges, equilibria are found at the midpoints. Each says whether it is
    ``robust``: subgame perfect for *every* payoff in the ranges. If not, ``weak_point`` names who
    could gain most, and where. ``payoff_ranges`` is what players can get if all do as planned.

    Limit: inside a part held together by hidden moves, only Nash equilibrium is required, so a
    threat there can still be empty. For two players, ``trembling_hand`` rules those out."""
    return _perfect(tree, _Solver(tree, max_support_size))


def _perfect(tree, s: _Solver) -> dict:
    from .ranges import _proofs, _robustness
    notes = s.notes + tree.notes
    plans = [plan for _, plan in s.solutions]
    more = _robustness(tree, plans) if tree.has_ranges else [{}] * len(plans)
    return {"equilibria": [{**_describe(tree, plan), "proof": p, **m} for plan, p, m in zip(plans, _proofs(tree, plans), more)],
            "perfect_information": tree.perfect_information, "truncated": s.truncated,
            **({"notes": notes} if notes else {})}


def empty_threats(tree: GameTree, max_support_size: int = 14) -> list[dict]:
    """Pure Nash equilibria of the payoff table that ``subgame_perfect`` rejects: they need
    somebody to act against their own interest in a situation the plan avoids. If nothing is hidden, ``weak_point`` says
    who would break their word, where, and what they gain. If ``subgame_perfect`` notes that
    equilibria may be missing, an entry here can be a false alarm."""
    _table(tree, 0, {})                                           # complain about the size before the hard work
    return _empty(tree, _Solver(tree, max_support_size))


def _empty(tree, s: _Solver) -> list[dict]:
    if s.truncated:
        raise ValueError(f"too many ties: more than {MAX_SOLUTIONS} subgame-perfect equilibria")
    game, plans = _table(tree, 0, {})
    good = {tuple(tuple(sorted((q, int(x.argmax())) for q, x in plan.items() if q in kept)) for kept in keeps)
            for _, plan in s.solutions for keeps in [_led_to(tree, plan)]
            if all(plan[q].max() > 1 - 1e-9 for kept in keeps for q in kept)}
    out = []
    for p in pure_nash(game):
        chosen = [plans[i][a] for i, a in enumerate(p)]
        if tuple(tuple(sorted(c.items())) for c in chosen) in good:
            continue
        plan = {q: a for c in chosen for q, a in c.items()}
        entry = {"profile": list(game.profile_label(p)),
                 "payoffs": _describe(tree, {q: np.eye(len(tree.infos[q].actions))[a] for q, a in plan.items()})["payoffs"]}
        if tree.perfect_information:
            entry["weak_point"] = _weak_point(tree, plan, s.tol)
        out.append(entry)
    return out


def _led_to(tree, plan) -> list[set[int]]:
    """Per player: the situations their own choices in ``plan`` can lead to."""
    out: list[set[int]] = [set() for _ in tree.players]
    for q, info in enumerate(tree.infos):
        if q in plan and all(r in plan and plan[r][a] > 0.5 for r, a in info.before):
            out[info.player].add(q)
    return out


def _weak_point(tree, plan, tol) -> dict:
    V = tree.U.copy()
    for k in range(len(tree.nodes) - 1, -1, -1):
        x = tree.nodes[k]
        if x.player == CHANCE:
            V[k] = np.array(x.probs) @ V[x.children]
        elif x.player != END:
            v = V[x.children]
            best = int(v[:, x.player].argmax())
            a = plan.get(x.info, best)
            if v[best, x.player] > v[a, x.player] + tol:
                return {"player": tree.players[x.player], "at": tree.infos[x.info].name, "says": x.actions[a],
                        "would_do": x.actions[best], "gain": float(v[best, x.player] - v[a, x.player]),
                        "could_gain": float(v[best, x.player] - v[a, x.player])}
            V[k] = v[a]
    raise RuntimeError("no weak point found")                     # cannot happen: it would be subgame perfect


def _report(tree: GameTree, max_support_size: int = 14, max_rows: int | None = None) -> dict:
    """Everything about one tree, for the command line, the MCP server and the website."""
    s = _Solver(tree, max_support_size, max_rows)
    out = _perfect(tree, s)
    try:
        out["empty_threats"] = _empty(tree, s)
    except ValueError as e:
        out["empty_threats"] = None
        out["notes"] = [*out.get("notes", []), f"empty threats were not searched: {e}"]
    if tree.has_ranges and tree.perfect_information:
        from .ranges import possible_play
        out["possible_play"] = possible_play(tree)
        if len(out["possible_play"]["outcomes"]) > 100:
            del out["possible_play"]["outcomes"]
    if any(len(e["outcomes"]) > 100 for e in out["equilibria"]):
        for e in out["equilibria"]:
            del e["outcomes"]
        out["notes"] = [*out.get("notes", []), "outcomes are left out because there are more than 100"]
    return out


# --------------------------------------------------------------------- sweep
def tree_sweep(tree: GameTree, what: str = "theta", low: float | None = None, high: float = 1.0,
               theta: float = 0.0, envy: float = 0.0, guilt: float = 0.0,
               vary: Sequence[str | int] | None = None) -> dict:
    """How play changes as a trait moves: ``what`` is "theta", "envy" or "guilt", for the
    players in ``vary`` (default all). The others keep ``theta``, ``envy`` and ``guilt``.

    Only for trees in which nothing is hidden. Every comparison a player makes is linear in
    the trait, so the ``thresholds`` are exact. Each of the ``segments`` between them lists the
    subgame-perfect ``equilibria``, as in ``subgame_perfect``."""
    if what not in ("theta", "envy", "guilt"):
        raise ValueError(f"what must be theta, envy or guilt, got {what!r}")
    if not tree.perfect_information:
        raise ValueError("tree_sweep needs a tree in which nothing is hidden; "
                         "use subgame_perfect(tree.with_traits(...)) at single values instead")
    low = (-1.0 if what == "theta" else 0.0) if low is None else low
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"need finite low < high, got {low}, {high}")
    who = np.ones(tree.n, bool)
    if vary is not None:
        who[:] = False
        for p in vary:
            if p not in tree.players and not (isinstance(p, int) and 0 <= p < tree.n):
                raise ValueError(f"unknown player {p!r}")
            who[tree.players.index(p) if p in tree.players else p] = True
    fixed = {"theta": _per_player(tree, theta, "theta"), "envy": _per_player(tree, envy, "envy"),
             "guilt": _per_player(tree, guilt, "guilt")}

    def at(t):
        return tree.with_traits(**{**fixed, what: np.where(who, t, fixed[what])})
    B, C = at(0.0).U, at(1.0).U
    C = C - B                                                     # payoffs are B + t * C
    tol = 1e-12 * max(1.0, float(np.abs(B).max()), float(np.abs(C).max()))
    cuts, solved, inside = [low, high], {}, set()
    while True:
        new = []
        for a, b in zip(cuts, cuts[1:]):
            if (a, b) in solved:
                continue
            s = _Solver(at((a + b) / 2), 14)
            if s.truncated:
                raise ValueError(f"too many ties: more than {MAX_SOLUTIONS} equilibria near {what} = {(a + b) / 2:g}")
            plans = [{q: int(x.argmax()) for q, x in plan.items()} for _, plan in s.solutions]
            solved[a, b] = plans
            for plan in plans:
                key = tuple(sorted(plan.items()))
                if key not in inside:
                    inside.add(key)
                    new += _turning_points(tree, plan, B, C, tol)
        merged = [low]
        for x in sorted({*cuts[1:-1], *new}):
            if merged[-1] + 1e-9 < x < high - 1e-9:
                merged.append(float(x))
        merged.append(high)
        if merged == cuts:
            break
        cuts = merged
    segments: list[dict] = []
    keys: list = []
    for a, b in zip(cuts, cuts[1:]):
        key = {tuple(sorted(p.items())) for p in solved[a, b]}
        if keys and keys[-1] == key:
            segments[-1]["to"] = float(b)
            continue
        keys.append(key)
        eqs = [_describe(tree, {q: np.eye(len(tree.infos[q].actions))[x] for q, x in p.items()}) for p in solved[a, b]]
        segments.append({"from": float(a), "to": float(b), "equilibria": eqs})
    note = "; ".join(at(np.nextafter(high, low)).notes)
    return {"what": what, "low": float(low), "high": float(high), "thresholds": [s["from"] for s in segments[1:]],
            "segments": segments, **({"note": note} if note else {})}


def _turning_points(tree, plan, B, C, tol) -> list[float]:
    """Trait levels at which some choice in ``plan`` ties with an alternative."""
    b, c, out = B.copy(), C.copy(), []
    for k in range(len(tree.nodes) - 1, -1, -1):
        x = tree.nodes[k]
        if x.player == CHANCE:
            b[k], c[k] = np.array(x.probs) @ b[x.children], np.array(x.probs) @ c[x.children]
        elif x.player != END:
            i, best = x.player, x.children[plan[x.info]]
            for other in x.children:
                slope = c[other, i] - c[best, i]
                if abs(slope) > tol:
                    out.append((b[best, i] - b[other, i]) / slope)
            b[k], c[k] = b[best], c[best]
    return out
