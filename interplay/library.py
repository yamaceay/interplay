"""Classic games, each chosen to exercise a specific feature."""
from __future__ import annotations

import numpy as np

from .game import Game
from .tree import GameTree, load_tree


def prisoners_dilemma() -> Game:
    """Strict pure dominance solves it; the result is Pareto-inefficient."""
    return Game.from_bimatrix([[3, 0], [5, 1]], [[3, 5], [0, 1]], players=["Row", "Col"],
                              strategies=[["Cooperate", "Defect"]] * 2)


def mixed_dominance_example() -> Game:
    """'Middle' is dominated only by a 50/50 mix of Top and Bottom -- pure-strategy checks miss it."""
    return Game.from_bimatrix([[3, 0], [1, 1], [0, 3]], [[0, 0], [0, 0], [0, 0]],
                              strategies=[["Top", "Middle", "Bottom"], ["Left", "Right"]])


def weak_order_dependence() -> Game:
    """Order of weak elimination changes the predicted *payoffs*: (2,1) vs (1,1)."""
    A = [[1, 0], [1, 2], [0, 2]]
    B = [[1, 0], [1, 1], [0, 1]]
    return Game.from_bimatrix(A, B, strategies=[["T", "M", "B"], ["L", "R"]])


def battle_of_sexes() -> Game:
    """Coordination with conflicting preferences: two pure equilibria and one mixed."""
    return Game.from_bimatrix([[2, 0], [0, 1]], [[1, 0], [0, 2]],
                              strategies=[["Opera", "Football"]] * 2)


def chicken() -> Game:
    """Has a correlated equilibrium with higher welfare than any Nash equilibrium."""
    return Game.from_bimatrix([[6, 2], [7, 0]], [[6, 7], [2, 0]],
                              strategies=[["Swerve", "Straight"]] * 2)


def matching_pennies() -> Game:
    """Zero-sum with no pure equilibrium; the unique equilibrium mixes 50/50."""
    return Game.from_bimatrix([[1, -1], [-1, 1]], strategies=[["H", "T"]] * 2)


def rock_paper_scissors() -> Game:
    """Zero-sum cycle; the unique equilibrium is uniform and every strategy is undominated."""
    A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    return Game.from_bimatrix(A, strategies=[["R", "P", "S"]] * 2)


def stag_hunt() -> Game:
    """Payoff-dominant (Stag) vs risk-dominant (Hare) equilibrium."""
    return Game.from_bimatrix([[4, 0], [3, 3]], [[4, 3], [0, 3]],
                              strategies=[["Stag", "Hare"]] * 2)


def guess_two_thirds(n_players: int = 2, max_guess: int = 10, p: float = 2 / 3) -> Game:
    """Keynesian beauty contest: closest to p * mean wins (ties split). Dominance-solvable."""
    shape = (max_guess + 1,) * n_players
    U = np.zeros((*shape, n_players))
    for prof in np.ndindex(*shape):
        target = p * np.mean(prof)
        d = np.abs(np.array(prof) - target)
        winners = np.flatnonzero(d == d.min())
        U[prof][winners] = 1.0 / len(winners)
    return Game(U, strategies=[[str(g) for g in range(max_guess + 1)]] * n_players)


def travelers_dilemma(low: int = 2, high: int = 10, bonus: int = 2) -> Game:
    """Iterated strict dominance unravels all the way down to the minimum claim."""
    claims = list(range(low, high + 1))
    m = len(claims)
    A = np.zeros((m, m))
    for a, x in enumerate(claims):
        for b, y in enumerate(claims):
            A[a, b] = x if x == y else (x + bonus if x < y else y - bonus)
    return Game.from_bimatrix(A, A.T, strategies=[[str(c) for c in claims]] * 2)


def cournot(quantities=range(0, 7), a: float = 12, c: float = 0) -> Game:
    """Discretized Cournot duopoly, price = a - Q. Dominance-solvable to the Cournot point."""
    q = list(quantities)
    m = len(q)
    U = np.zeros((m, m, 2))
    for i, x in enumerate(q):
        for j, y in enumerate(q):
            P = max(a - x - y, 0)
            U[i, j] = [(P - c) * x, (P - c) * y]
    return Game(U, players=["Firm1", "Firm2"], strategies=[[str(x) for x in q]] * 2)


def three_player_public_goods(endow: float = 1.0, mult: float = 1.8) -> Game:
    """3 players contribute or not; pot multiplied and split. Defect strictly dominates."""
    U = np.zeros((2, 2, 2, 3))
    for prof in np.ndindex(2, 2, 2):
        pot = mult * endow * sum(prof)
        for i in range(3):
            U[prof][i] = endow * (1 - prof[i]) + pot / 3
    return Game(U, strategies=[["Keep", "Give"]] * 3)


def ultimatum() -> Game:
    """Split 10, take it or leave it. Envious responders turn down 8-2; from a selfish one, that threat is empty."""
    return Game.from_bimatrix([[5, 5], [8, 0]], [[5, 5], [2, 0]], players=["Proposer", "Responder"],
                              strategies=[["Fair", "Greedy"], ["Accept any", "Reject greedy"]])


def legacy_payoff() -> Game:
    """The 4x4 game from the original st.py (examples/legacy_4x4.json)."""
    A = np.array([[0, 0, 0, 0], [0, 0, -1, -1], [0, 1, 0, -1], [0, 1, 1, 0]], float)
    return Game.from_bimatrix(A)


# --------------------------------------------------------------- game trees
def _split(a: float, b: float) -> dict:
    return {"payoffs": [a, b]}


def _tree(players: list[str], root: dict) -> GameTree:
    return load_tree({"players": players, "root": root})


def ultimatum_tree() -> GameTree:
    """Split 10, take it or leave it, with the order of moves: is the threat to refuse real?"""
    return _tree(["Proposer", "Responder"], {"player": "Proposer", "actions": {
        share: {"player": "Responder", "actions": {"Accept": _split(10 - x, x), "Refuse": _split(0, 0)}}
        for share, x in (("Fair", 5), ("Greedy", 2))}})


def entry_tree() -> GameTree:
    """A newcomer considers entering a market; the incumbent threatens a price war."""
    return _tree(["Newcomer", "Incumbent"], {"player": "Newcomer", "actions": {
        "Stay out": _split(0, 10),
        "Enter": {"player": "Incumbent", "actions": {"Fight": _split(-2, 1), "Share": _split(4, 4)}}}})


def centipede_tree(rounds: int = 6) -> GameTree:
    """A growing pot: take the bigger share now, or pass and trust the other? Selfish players take at once."""
    node = _split(rounds + 1, rounds + 1)
    for k in range(rounds, 0, -1):
        first = k % 2 == 1
        taker, other = k + 2, k - 1
        node = {"player": "Ann" if first else "Bob", "actions": {
            "Take": _split(taker, other) if first else _split(other, taker), "Pass": node}}
    return _tree(["Ann", "Bob"], node)


def poker_tree() -> GameTree:
    """One-card poker: Ann sees her card and may bet; Bob calls or folds without seeing it. Bluffing pays, sometimes."""
    def hand(sign):
        return {"player": "Ann", "actions": {
            "Check": _split(sign, -sign),
            "Bet": {"player": "Bob", "info": "Ann bets", "actions": {"Call": _split(2 * sign, -2 * sign), "Fold": _split(1, -1)}}}}
    return _tree(["Ann", "Bob"], {"chance": {"High card": {"prob": 0.5, "then": hand(1)}, "Low card": {"prob": 0.5, "then": hand(-1)}}})


def _hand(won: float, house: float) -> dict:
    """Ann wins ``won`` from Bob, or loses it; the house keeps a share of the pot, except in a draw."""
    cut = 2 * house * abs(won)
    return _split(won - cut * (won > 0), -won - cut * (won < 0))


def kuhn_tree(house: float = 0.0) -> GameTree:
    """Kuhn poker: three cards, one bet, and the second player has the edge (1/18 per hand).

    ``house`` is the share of every pot the house keeps, 0.05 = 5%. It also applies when a hand ends
    with a fold, although many card rooms take nothing from hands that end early."""
    cards = "JQK"

    def play(a, b, past=""):
        won = 1 if a > b else -1
        if past in ("check check", "bet call", "check bet call"):
            stake = 1 if past == "check check" else 2
            return _hand(won * stake, house)
        if past.endswith("fold"):
            return _hand(1 if past == "bet fold" else -1, house)
        ann = past in ("", "check bet")
        return {"player": "Ann" if ann else "Bob", "info": cards[a if ann else b] + (f" after {past}" if past else " to start"),
                "actions": {m: play(a, b, f"{past} {m}".strip()) for m in (("fold", "call") if "bet" in past else ("check", "bet"))}}
    return _tree(["Ann", "Bob"], {"chance": {f"{cards[a]}{cards[b]}": {"prob": 1 / 6, "then": play(a, b)}
                                             for a in range(3) for b in range(3) if a != b}})


def leduc_tree(house: float = 0.0, ranks: int = 3) -> GameTree:
    """Leduc poker: six cards, two rounds of betting and a shared card.

    ``house`` works as in ``kuhn_tree``. ``ranks`` (2 to 13) makes the deck bigger: two cards of each."""
    if ranks not in range(2, 14):
        raise ValueError(f"ranks must be 2 to 13, got {ranks!r}")
    cards = "A23456789TJQK"[-ranks:]

    def play(a, b, board, paid, past, bets, story):
        """``past``: moves this round. ``bets``: bets and raises this round, at most two."""
        ann = len(past) % 2 == 0
        size = 2 if board is None else 4
        moves = {}
        for m in (("fold", "call") if bets else ("check",)) + (("raise" if bets else "bet",) if bets < 2 else ()):
            now, told = list(paid), f"{story} {m}"
            if m == "fold":
                moves[m] = _hand(-paid[0] if ann else paid[1], house)
                continue
            if m == "call":
                now[not ann] = paid[ann]
            elif m != "check":
                now[not ann] = paid[ann] + size
            if m == "call" or (m == "check" and past):
                moves[m] = deal(a, b, now, told) if board is None else show(a, b, board, now[0])
            else:
                moves[m] = play(a, b, board, now, (*past, m), bets + (m != "check"), told)
        return {"player": "Ann" if ann else "Bob", "info": f"{cards[a if ann else b]}:{story or ' to start'}", "actions": moves}

    def deal(a, b, paid, story):
        left = [2 - (a == c) - (b == c) for c in range(ranks)]
        return {"chance": {cards[c]: {"prob": n / (2 * ranks - 2), "then": play(a, b, c, paid, (), 0, f"{story}, {cards[c]} shown,")}
                           for c, n in enumerate(left) if n}}

    def show(a, b, board, stake):
        won = 0 if a == b else 1 if a == board or (b != board and a > b) else -1
        return _hand(won * stake, house)
    return _tree(["Ann", "Bob"], {"chance": {f"{cards[a]}{cards[b]}": {"prob": (1 if a == b else 2) / (ranks * (2 * ranks - 1)), "then": play(a, b, None, [1, 1], (), 0, "")}
                                             for a in range(ranks) for b in range(ranks)}})


TREES = {f.__name__.removesuffix("_tree"): f
         for f in [ultimatum_tree, entry_tree, centipede_tree, poker_tree, kuhn_tree, leduc_tree]}

ALL = {f.__name__: f for f in [prisoners_dilemma, mixed_dominance_example, weak_order_dependence,
                               battle_of_sexes, chicken, matching_pennies, rock_paper_scissors,
                               stag_hunt, guess_two_thirds, travelers_dilemma, cournot,
                               three_player_public_goods, ultimatum, legacy_payoff]}
