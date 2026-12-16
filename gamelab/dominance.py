"""Dominance, rationalizability and iterated elimination -- with certificates.

Extends the original st.py along five axes:

1. *What dominates*: pure strategies (st.py) and mixed strategies (LP).
2. *How strongly*: strict vs weak, plus a numeric **margin** (how much payoff
   noise the conclusion survives) and the opponent profiles where it is tight.
3. *Under uncertainty*: interval payoffs -> **robust** dominance that holds for
   every payoff realisation in the box.
4. *Duality*: every non-dominated strategy gets a **belief witness** (a belief
   about opponents under which it is a best response) -- Pearce's lemma.
5. *Order*: strict elimination is order-independent; weak elimination is not,
   so we (a) run the canonical maximal-simultaneous version (iterated
   admissibility) and (b) explore the full **elimination graph** of all
   orders, with memoisation, and report every terminal reduced game.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .deviation import TOL, lp
from .game import Game

Kind = Literal["strict", "weak"]
By = Literal["pure", "mixed"]


# --------------------------------------------------------------------------- data
@dataclass
class Certificate:
    """Proof that `player`'s strategy `dominated` is dominated in the current game."""
    player: int
    player_name: str
    dominated: str                      # label
    kind: Kind
    by: By
    mixture: dict[str, float]           # dominating (mixed) strategy, label -> prob
    margin: float                       # min_k gain; >0 for strict
    total_slack: float                  # sum_k gain
    tight_against: list[dict[str, str]] # opponent profiles where gain == margin
    strictly_better_against: list[dict[str, str]]
    robust: bool = False

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class BeliefWitness:
    """Belief over opponent profiles under which `strategy` is a best response."""
    player: int
    strategy: str
    belief: dict[tuple[str, ...], float]  # opponent-profile labels -> prob
    slack: float                          # min_b E[u(a) - u(b)] (>=0 iff BR)


# ------------------------------------------------------------------ single checks
def _matrices(game: Game, i: int, robust: bool):
    """(dominator payoffs, dominated payoffs). Robust: dominator gets its worst
    case (low), dominated gets its best case (high)."""
    if robust and game.has_intervals:
        return game.payoff_matrix(i, game.U_low), game.payoff_matrix(i, game.U_high)
    M = game.payoff_matrix(i)
    return M, M


def _make_cert(game, i, a, q, gain, kind, by, robust, tol):
    margin = float(gain.min())
    tight = [game.opponent_label(i, int(k)) for k in np.flatnonzero(gain <= margin + 1e-7)]
    strictly_better = [game.opponent_label(i, int(k)) for k in np.flatnonzero(gain > tol)]
    mix = {game.label(i, b): float(round(q[b], 12)) for b in np.flatnonzero(q > tol)}
    return Certificate(i, game.players[i], game.label(i, a), kind, by, mix, margin + 0.0,
                       float(gain.sum()), tight, strictly_better, robust and game.has_intervals)


def check_dominated(game: Game, i: int, a: int, kind: Kind = "strict", by: By = "pure",
                    robust: bool = False, tol: float = TOL) -> Certificate | None:
    """Is player i's local strategy a dominated? Returns a certificate or None."""
    Dom, Sub = _matrices(game, i, robust)
    m, K = Dom.shape
    if m < 2:
        return None
    ua = Sub[a]

    if by == "pure":
        best = None
        for b in range(m):
            if b == a:
                continue
            g = Dom[b] - ua
            ok = g.min() > tol if kind == "strict" else (g.min() >= -tol and g.max() > tol)
            if ok and (best is None or (g.min(), g.sum()) > (best[1].min(), best[1].sum())):
                best = (b, g)
        if best is None:
            return None
        q = np.zeros(m); q[best[0]] = 1.0
        return _make_cert(game, i, a, q, best[1], kind, by, robust, tol)

    # mixed: prefer the simplest certificate -- a pure dominator if one exists
    pure = check_dominated(game, i, a, kind, "pure", robust, tol)
    if pure is not None:
        return pure

    # mixed: variables x = (q_0..q_{m-1}, t)
    bounds = [(0, 0) if b == a else (0, 1) for b in range(m)]
    A_eq_simplex = np.r_[np.ones(m), 0.0][None, :]
    if kind == "strict":
        # max eps  s.t.  Dom^T q - eps >= ua   <=>  -Dom^T q + eps <= -ua
        A_ub = np.c_[-Dom.T, np.ones(K)]
        res = lp(np.r_[np.zeros(m), 1.0], A_ub, -ua, A_eq_simplex, [1.0],
                 bounds + [(None, None)], maximize=True)
        if not res.ok or res.value <= tol:
            return None
        q = res.x[:m]
    else:
        # max sum_k s_k  s.t.  Dom^T q - s = ua, s >= 0   (substitute s)
        # => max 1^T Dom^T q  s.t.  Dom^T q >= ua
        c = np.r_[Dom.sum(axis=1), 0.0]
        A_ub = np.c_[-Dom.T, np.zeros(K)]
        res = lp(c, A_ub, -ua, A_eq_simplex, [1.0], bounds + [(0, 0)], maximize=True)
        if not res.ok or res.value - ua.sum() <= tol:
            return None
        q = res.x[:m]
    gain = Dom.T @ q - ua
    return _make_cert(game, i, a, q, gain, kind, by, robust, tol)


def dominated_strategies(game: Game, i: int, kind: Kind = "strict", by: By = "pure",
                         robust: bool = False, tol: float = TOL) -> list[tuple[int, Certificate]]:
    out = []
    for a in range(game.shape[i]):
        c = check_dominated(game, i, a, kind, by, robust, tol)
        if c is not None:
            out.append((a, c))
    return out


def dominance_margin(game: Game, i: int, a: int, robust: bool = False) -> float:
    """eps* = max_q min_k [ (q.U)(k) - u(a,k) ]  (q mixed over the *other* strategies).

    eps* > 0: strictly dominated, and stays so under any payoff perturbation of
              sup-norm < eps*/2.
    eps* <= 0: not dominated; -eps* is how much a's payoffs would have to drop
              (uniformly) before it became dominated. By LP duality -eps* equals
              the best-response slack of `best_response_witness`.
    """
    Dom, Sub = _matrices(game, i, robust)
    m, K = Dom.shape
    if m < 2:
        return -np.inf
    bounds = [(0, 0) if b == a else (0, 1) for b in range(m)] + [(None, None)]
    res = lp(np.r_[np.zeros(m), 1.0], np.c_[-Dom.T, np.ones(K)], -Sub[a],
             np.r_[np.ones(m), 0.0][None, :], [1.0], bounds, maximize=True)
    return res.value + 0.0


def best_response_witness(game: Game, i: int, a: int) -> BeliefWitness:
    """Find a (correlated) belief over opponent profiles maximising
    min_b E_mu[u_i(a) - u_i(b)]. Slack >= 0 iff a is a best response to some belief
    iff a is NOT strictly dominated by any mixed strategy (Pearce 1984).

    Note: for n >= 3 this uses *correlated* beliefs. With independent beliefs the
    equivalence can fail (a strategy may be undominated yet never a BR to any
    product belief)."""
    M = game.payoff_matrix(i)
    m, K = M.shape
    others = [b for b in range(m) if b != a]
    if not others:
        mu = np.full(K, 1.0 / K)
        slack = np.inf
    else:
        # variables (mu_1..mu_K, delta): max delta s.t. sum_k mu_k (M[a,k]-M[b,k]) >= delta
        A_ub = np.c_[-(M[a] - M[others]), np.ones(len(others))]
        res = lp(np.r_[np.zeros(K), 1.0], A_ub, np.zeros(len(others)),
                 np.r_[np.ones(K), 0.0][None, :], [1.0], [(0, 1)] * K + [(None, None)],
                 maximize=True)
        mu, slack = res.x[:K], res.value
    profs = game.opponent_profiles(i)
    others_idx = [j for j in range(game.n) if j != i]
    belief = {tuple(game.strategies[j][s] for j, s in zip(others_idx, profs[k])): float(mu[k])
              for k in np.flatnonzero(mu > 1e-9)}
    return BeliefWitness(i, game.label(i, a), belief, float(slack) + 0.0)


# ---------------------------------------------------------- iterated elimination
@dataclass
class Reduction:
    game: Game                               # reduced game (labels preserved)
    rounds: list[list[Certificate]]          # certificates per round
    settings: dict = field(default_factory=dict)

    @property
    def solved(self) -> bool:
        return all(m == 1 for m in self.game.shape)

    @property
    def survivors(self) -> dict[str, list[str]]:
        return {p: list(s) for p, s in zip(self.game.players, self.game.strategies)}


def iterated_elimination(game: Game, kind: Kind = "strict", by: By = "mixed",
                         robust: bool = False, players: list[int] | None = None,
                         tol: float = TOL) -> Reduction:
    """Remove *all* dominated strategies of *all* players simultaneously each round
    until nothing changes.

    - kind='strict': iterated strict dominance (order-independent result; with
      by='mixed' and correlated beliefs this is exactly correlated rationalizability).
    - kind='weak':   iterated admissibility / maximal simultaneous deletion of
      weakly dominated strategies (the canonical order; cf. Brandenburger,
      Friedenberg & Keisler 2008). Other orders can give other answers -- see
      `elimination_graph`.
    """
    players = list(range(game.n)) if players is None else players
    g, rounds = game, []
    while True:
        this_round, keep = [], [list(range(m)) for m in g.shape]
        for i in players:
            dom = dominated_strategies(g, i, kind, by, robust, tol)
            if len(dom) == g.shape[i]:      # never delete everything (can't happen for strict)
                dom = dom[:-1]
            for a, cert in dom:
                keep[i].remove(a)
                this_round.append(cert)
        if not this_round:
            break
        rounds.append(this_round)
        g = g.restrict(keep)
    return Reduction(g, rounds, dict(kind=kind, by=by, robust=robust))


@dataclass
class EliminationGraph:
    root: Game
    states: dict                     # state -> list of (edge_label, next_state)
    terminals: list                  # terminal states
    paths: dict                      # terminal -> one path (list of edge labels)
    truncated: bool

    def state_game(self, state) -> Game:
        return self.root.restrict(state)

    def summary(self) -> dict:
        terms = [self.state_game(t) for t in self.terminals]
        surv = [[set(g.strategies[i]) for g in terms] or [set()] for i in range(self.root.n)]
        return {
            "n_states": len(self.states),
            "n_terminals": len(self.terminals),
            "order_dependent": len(self.terminals) > 1,
            "truncated": self.truncated,
            "survive_in_all": {self.root.players[i]: sorted(set.intersection(*surv[i]))
                               for i in range(self.root.n)},
            "survive_in_some": {self.root.players[i]: sorted(set.union(*surv[i]))
                                for i in range(self.root.n)},
            "terminals": [{"survivors": {p: s for p, s in zip(g.players, g.strategies)},
                           "solved": all(m == 1 for m in g.shape),
                           "example_order": self.paths[t]} for g, t in zip(terms, self.terminals)],
        }


def elimination_graph(game: Game, kind: Kind = "weak", by: By = "pure",
                      step: Literal["strategy", "player"] = "strategy",
                      max_states: int = 20000, tol: float = TOL) -> EliminationGraph:
    """Explore every elimination order (DFS over reduced games, memoised).

    step='strategy': each edge removes one dominated strategy.
    step='player'  : each edge removes all currently dominated strategies of one
                     player (what st.py's DFS tried to do).
    Terminal = no player has a dominated strategy. For strict dominance there is
    exactly one terminal; with weak dominance there can be many.
    """
    root_state = tuple(tuple(range(m)) for m in game.shape)
    states, paths, terminals = {}, {root_state: []}, []
    queue, truncated = deque([root_state]), False
    while queue:
        s = queue.pop()          # depth-first: reaches end states early if truncated
        if s in states:
            continue
        if len(states) >= max_states:
            truncated = True
            break
        g = game.restrict(s)
        edges = []
        for i in range(game.n):
            dom = dominated_strategies(g, i, kind, by, False, tol)
            if not dom:
                continue
            removals = [[a] for a, _ in dom] if step == "strategy" else [[a for a, _ in dom]]
            for rem in removals:
                if len(rem) >= len(s[i]):
                    continue
                nxt = list(s)
                nxt[i] = tuple(x for j, x in enumerate(s[i]) if j not in rem)
                nxt = tuple(nxt)
                label = f"{game.players[i]} drops {[g.label(i, a) for a in rem]}"
                edges.append((label, nxt))
                if nxt not in paths:
                    paths[nxt] = paths[s] + [label]
                queue.append(nxt)
        states[s] = edges
        if not edges:
            terminals.append(s)
    return EliminationGraph(game, states, terminals, {t: paths[t] for t in terminals}, truncated)


def strategy_report(game: Game) -> list[dict]:
    """Per strategy: dominance margin, pure/mixed strict/weak status, and either a
    dominance certificate or a belief witness. A compact 'rationality profile'."""
    rows = []
    for i in range(game.n):
        for a in range(game.shape[i]):
            cert = (check_dominated(game, i, a, "strict", "pure")
                    or check_dominated(game, i, a, "strict", "mixed")
                    or check_dominated(game, i, a, "weak", "pure")
                    or check_dominated(game, i, a, "weak", "mixed"))
            row = {"player": game.players[i], "strategy": game.label(i, a),
                   "margin": dominance_margin(game, i, a)}
            if cert:
                row["status"] = f"{cert.kind}ly dominated ({cert.by})"
                row["certificate"] = cert.to_dict()
            else:
                w = best_response_witness(game, i, a)
                row["status"] = "undominated"
                row["belief_witness"] = {"belief": {" & ".join(k): v for k, v in w.belief.items()},
                                         "slack": w.slack}
            rows.append(row)
    return rows
