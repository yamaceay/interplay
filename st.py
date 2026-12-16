"""Iterated elimination of dominated strategies -- original CLI, rebuilt on gamelab.

    python st.py -p payoff.json            # all weak-elimination orders (what the old DFS meant to do)
    python st.py -p payoff.json --strict   # order-independent strict elimination, mixed dominators

Fixes vs. the first version:
  * strategy labels survive deletions (old code re-numbered indices after each step,
    so the 'history' it printed was wrong after the first deletion);
  * branches no longer share one mutable `history` list;
  * results are reported even when elimination stops before a 1x1 game
    (old code returned an empty set for the bundled payoff.json);
  * repeated sub-games are memoised instead of re-explored;
  * argparse no longer runs on import.
"""
import argparse
import os

from gamelab import Game, elimination_graph, iterated_elimination
from gamelab.analyze import to_markdown, analyze


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payoff", "-p", default=None, help="path to payoff tensor JSON")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--full", action="store_true", help="full gamelab report")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    game = Game.load(args.payoff) if args.payoff and os.path.exists(args.payoff) \
        else Game.random([2, 2, 2], seed=args.seed)
    print(game, "\n")
    if args.full:
        print(to_markdown(analyze(game)))
        return
    if args.strict:
        r = iterated_elimination(game, "strict", "mixed")
        for k, rnd in enumerate(r.rounds, 1):
            for c in rnd:
                print(f"round {k}: {c.player_name} won't play {c.dominated}  (dominated by {c.mixture}, margin {c.margin:.3g})")
        print("survivors:", r.survivors)
        return
    eg = elimination_graph(game, "weak", "pure", step="player")
    s = eg.summary()
    print(f"{s['n_terminals']} end state(s) over all elimination orders:")
    for t in s["terminals"]:
        print("  ", t["survivors"], "<- solved" if t["solved"] else "", "| order:", " -> ".join(t["example_order"]))


if __name__ == "__main__":
    main()
