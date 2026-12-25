"""CLI:  interplay analyze GAME.json [--json]
        interplay eliminate GAME.json [--strict]       (all weak-elimination end states, or IESDS)
        interplay tradeoff GAME.json --alpha 0.7 [--over CE|CCE|nash|pure] [--frontier]
        interplay bargain GAME.json [--rule nash|kalai_smorodinsky|egalitarian] [--over CE|CCE|hull]
        interplay traits GAME.json --theta 0.5 [--rules JSON] [--sweep LOW HIGH [--vary 0]]
        interplay beliefs GAME.json --types JSON [--sweep TYPE [--vary 0]]
        interplay repeat GAME.json [--target S1 S2 [--strategies tit_for_tat [--delta 0.9]]]
        interplay reply GAME.json --against 1 --target S1 S2 --delta 0.9 [--history JSON]
        interplay tree TREE.json|NAME|list [--envy 0.5] [--sweep LOW HIGH --what envy] [--zero-sum | --slip 0.001 [--trust-own-moves] | --learn ROUNDS | --mediator [welfare] | --learn-mediator ROUNDS] [--table]
        interplay demo NAME | list
        interplay random 3 3 [--seed 1]
GAME.json may be a GameSpec, a compact {"payoffs": ...} object, or a bare payoff tensor.
TREE.json has "players" and nested moves under "root"; see interplay/tree.py.
"""
import argparse
import json
import sys

import numpy as np

from . import __version__, library
from .analyze import analyze, to_markdown
from .bargaining import RULES, SETS, bargaining_solution
from .bayesian import bayes_nash, belief_sweep, unknown_traits
from .dominance import elimination_graph, iterated_elimination
from .game import Game
from .mediator import learn_mediator, mediator
from .mistakes import trembling_hand
from .output import plain
from .repeated import STRATEGIES, critical_discount, patience_sweep, repeated_strategies
from .reply import best_reply
from .counterfactual import cfr
from .sequence import solve_zero_sum
from .spec import SpecError, game_to_spec, load_game
from .tradeoff import pareto_frontier, pareto_tradeoff
from .traits import trait_equilibria, trait_sweep
from .tree import GameTree, _report, load_tree, tree_sweep


def _print_json(out):
    json.dump(plain(out), sys.stdout, indent=2, ensure_ascii=False)
    print()


def _load(path: str, trees: bool = False) -> Game | GameTree:
    with open(path) as f:
        spec = json.load(f)
    if isinstance(spec, dict) and "root" in spec:
        if not trees:
            raise SpecError("this is a game tree; use 'interplay analyze' or 'interplay tree'")
        return load_tree(spec)
    return load_game(spec)[0]


def _eliminate(game: Game, strict: bool):
    if strict:
        r = iterated_elimination(game, "strict", "mixed")
        for k, rnd in enumerate(r.rounds, 1):
            for c in rnd:
                print(f"round {k}: {c.player_name} won't play {c.dominated}  "
                      f"(dominated by {c.mixture}, margin {c.margin:.3g})")
        print("survivors:", r.survivors)
        return
    s = elimination_graph(game, "weak", "pure", step="player").summary()
    print(f"{s['n_terminals']} end state(s) over all elimination orders"
          + (" (search truncated)" if s["truncated"] else "") + ":")
    for t in s["terminals"]:
        print("  ", t["survivors"], "<- solved" if t["solved"] else "",
              "| order:", " -> ".join(t["example_order"]) or "(nothing to remove)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="interplay", description="Game theory for finite games.")
    p.add_argument("--version", action="version", version=f"interplay {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="full report on a table or a tree; picks the right solver for a tree"); a.add_argument("path")
    a.add_argument("--json", action="store_true")
    e = sub.add_parser("eliminate", help="iterated elimination of dominated strategies")
    e.add_argument("path"); e.add_argument("--strict", action="store_true",
                                           help="strict dominance by mixed strategies (order-independent)")
    t = sub.add_parser("tradeoff", help="Pareto-optimal outcome favoring one player")
    t.add_argument("path"); t.add_argument("--alpha", type=float, default=0.5)
    t.add_argument("--over", choices=["CE", "CCE", "nash", "pure"], default="CE")
    t.add_argument("--players", type=int, nargs=2, default=[0, 1], metavar=("A", "B"))
    t.add_argument("--frontier", action="store_true", help="print the whole frontier instead")
    b = sub.add_parser("bargain", help="bargaining solution over a disagreement point")
    b.add_argument("path"); b.add_argument("--rule", choices=RULES, default="nash")
    b.add_argument("--alpha", type=float, default=0.5, help="bargaining power of player A")
    b.add_argument("--over", choices=SETS, default="CE")
    b.add_argument("--players", type=int, nargs=2, default=[0, 1], metavar=("A", "B"))
    b.add_argument("--weights", type=float, nargs="+", help="one per player; overrides --alpha")
    b.add_argument("--disagreement", type=float, nargs="+", help="one payoff per player (default: maxmin)")
    c = sub.add_parser("traits", help="players who care about each other's payoffs")
    c.add_argument("path")
    c.add_argument("--theta", type=float, nargs="+", default=[0.0], help="one number, or one per player")
    c.add_argument("--envy", type=float, nargs="+", default=[0.0], help="dislike of being behind: one number, or one per player")
    c.add_argument("--guilt", type=float, nargs="+", default=[0.0], help="dislike of being ahead: one number, or one per player")
    c.add_argument("--rules", type=json.loads, metavar="JSON",
                   help='exceptions, e.g. \'[{"player": 0, "when": {"Col": "Defect"}, "theta": 0}]\'')
    c.add_argument("--sweep", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="move a trait over this range and report the thresholds")
    c.add_argument("--what", choices=["theta", "envy", "guilt"], default="theta", help="with --sweep: which trait moves")
    c.add_argument("--vary", type=int, nargs="+", metavar="PLAYER",
                   help="with --sweep: only move these players' trait (the others keep theirs)")
    u = sub.add_parser("beliefs", help="players who don't know each other's traits")
    u.add_argument("path")
    u.add_argument("--types", type=json.loads, metavar="JSON", required=True,
                   help='e.g. \'[{"name": "kind", "theta": 0.8, "prob": 0.3}, '
                        '{"name": "selfish", "theta": 0, "prob": 0.7}]\', or one such list per player')
    u.add_argument("--sweep", metavar="TYPE", help="move this type's probability from 0 to 1 and report the thresholds")
    u.add_argument("--vary", type=int, nargs="+", metavar="PLAYER", help="with --sweep: only these players' probability")
    q = sub.add_parser("repeat", help="the game repeated forever: how patient must players be?")
    q.add_argument("path")
    q.add_argument("--target", nargs="+", metavar="S", help="profile to sustain, one strategy name per player")
    q.add_argument("--strategies", nargs="+", choices=STRATEGIES, help="test these instead (one, or one per player)")
    q.add_argument("--delta", type=float, help="with --strategies: test one patience level instead of sweeping")
    q.add_argument("--punishment", nargs="+", metavar="S", help="default: the only pure Nash equilibrium")
    q.add_argument("--punish-rounds", type=int, help="grim_trigger: forgive after this many rounds")
    w = sub.add_parser("reply", help="best move against someone whose strategy you can only guess")
    w.add_argument("path")
    w.add_argument("--against", type=int, default=1, metavar="PLAYER", help="index of the opponent (default 1)")
    w.add_argument("--target", nargs="+", metavar="S", required=True, help="profile their strategies aim at")
    w.add_argument("--delta", type=float, required=True, help="your patience, from 0 to below 1")
    w.add_argument("--history", type=json.loads, default=[], metavar="JSON",
                   help='profiles played so far, e.g. \'[["Defect", "Cooperate"]]\'')
    w.add_argument("--candidates", nargs="+", choices=STRATEGIES, default=STRATEGIES)
    w.add_argument("--prior", type=float, nargs="+", help="one probability per candidate")
    w.add_argument("--punishment", nargs="+", metavar="S", help="default: the only pure Nash equilibrium")
    w.add_argument("--noise", type=float, default=0.05, help="chance that a past move was a slip")
    x = sub.add_parser("tree", help="a game with an order of moves: which threats are real?")
    x.add_argument("path", help="a file, or the name of a built-in tree ('list' to list them)")
    for name, about in (("theta", "concern for the others"), ("envy", "dislike of being behind"), ("guilt", "dislike of being ahead")):
        x.add_argument(f"--{name}", type=float, nargs="+", default=[0.0], help=f"{about}: one number, or one per player")
    x.add_argument("--sweep", type=float, nargs=2, metavar=("LOW", "HIGH"), help="move a trait and report the thresholds")
    x.add_argument("--what", choices=["theta", "envy", "guilt"], default="theta", help="with --sweep: which trait moves")
    x.add_argument("--vary", type=int, nargs="+", metavar="PLAYER", help="with --sweep: only these players' trait")
    x.add_argument("--zero-sum", action="store_true", help="optimal play when one player wins what the other loses; "
                   "handles much bigger trees, e.g. leduc")
    x.add_argument("--slip", type=float, metavar="PROB", help="good play after mistakes: every action also happens by accident, with this probability")
    x.add_argument("--trust-own-moves", action="store_true", help="with --slip: players expect slips from the other player only")
    x.add_argument("--mediator", nargs="?", const="welfare", choices=["welfare", "egalitarian"], help="the best a mediator can do with advice that everybody wants to follow (small trees)")
    x.add_argument("--learn-mediator", type=int, metavar="ROUNDS", help="approximate advice for large trees")
    x.add_argument("--learn", type=int, metavar="ROUNDS", help="approximate plans for big trees, by playing this many rounds against itself")
    x.add_argument("--table", action="store_true", help="print the payoff table instead, as a file for the other commands")
    d = sub.add_parser("demo", help="analyze a library game ('list' to list them)")
    d.add_argument("name"); d.add_argument("--json", action="store_true")
    r = sub.add_parser("random", help="analyze a random game"); r.add_argument("shape", type=int, nargs="+")
    r.add_argument("--seed", type=int); r.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    if args.cmd == "demo" and args.name == "list":
        print("\n".join(f"{k}: {(v.__doc__ or '').strip().splitlines()[0]}" for k, v in {**library.ALL, **library.TREES}.items()))
        return
    if args.cmd == "tree":
        if args.path == "list":
            print("\n".join(f"{k}: {(v.__doc__ or '').strip().splitlines()[0]}" for k, v in library.TREES.items()))
            return
        if args.trust_own_moves and args.slip is None:
            p.error("--trust-own-moves needs --slip")
        try:
            if args.path in library.TREES:
                tree = library.TREES[args.path]()
            else:
                with open(args.path) as f:
                    tree = load_tree(json.load(f))
            traits = {k: v[0] if len(v) == 1 else v for k, v in (("theta", args.theta), ("envy", args.envy), ("guilt", args.guilt))}
            out = (tree_sweep(tree, args.what, *args.sweep, **traits, vary=args.vary) if args.sweep
                   else solve_zero_sum(tree.with_traits(**traits)) if args.zero_sum
                   else trembling_hand(tree.with_traits(**traits), args.slip, own_slips=not args.trust_own_moves) if args.slip is not None
                   else mediator(tree.with_traits(**traits), args.mediator) if args.mediator is not None
                   else learn_mediator(tree.with_traits(**traits), args.learn_mediator) if args.learn_mediator is not None
                   else cfr(tree.with_traits(**traits), args.learn) if args.learn is not None
                   else game_to_spec(tree.with_traits(**traits).to_game()) if args.table
                   else _report(tree.with_traits(**traits)))
        except (OSError, ValueError) as exc:
            p.error(str(exc))
        _print_json(out)
        return
    try:
        if args.cmd == "demo":
            if args.name not in library.ALL and args.name not in library.TREES:
                p.error(f"unknown demo {args.name!r}; try 'interplay demo list'")
            game = {**library.ALL, **library.TREES}[args.name]()
        elif args.cmd == "random":
            game = Game.random(args.shape, seed=args.seed)
        else:
            game = _load(args.path, trees=args.cmd == "analyze")
    except (OSError, json.JSONDecodeError, SpecError) as exc:
        p.error(str(exc))

    if args.cmd == "eliminate":
        print(str(game) + "\n")
        _eliminate(game, args.strict)
        return
    if args.cmd in ("tradeoff", "bargain"):
        try:
            out = (bargaining_solution(game, args.rule, args.alpha, args.players, args.over,
                                       args.weights, args.disagreement) if args.cmd == "bargain"
                   else pareto_frontier(game, args.players, args.over) if args.frontier
                   else pareto_tradeoff(game, args.alpha, args.players, args.over))
        except ValueError as exc:
            p.error(str(exc))
        _print_json(out)
        return
    if args.cmd == "traits":
        theta, envy, guilt = (x[0] if len(x) == 1 else x for x in (args.theta, args.envy, args.guilt))
        try:
            if args.rules is not None and not isinstance(args.rules, list):
                raise ValueError("--rules must be a JSON list")
            out = (trait_sweep(game, *args.sweep, theta=theta, vary=args.vary, rules=args.rules,
                               envy=envy, guilt=guilt, what=args.what) if args.sweep
                   else trait_equilibria(game, theta, args.rules, envy=envy, guilt=guilt))
        except ValueError as exc:
            p.error(str(exc))
        _print_json(out)
        return
    if args.cmd == "beliefs":
        try:
            bg = unknown_traits(game, args.types)
            out = belief_sweep(bg, args.sweep, args.vary) if args.sweep else bayes_nash(bg)
        except ValueError as exc:
            p.error(str(exc))
        _print_json(out)
        return
    if args.cmd == "repeat":
        try:
            if args.strategies is None:
                if args.delta is not None or args.punishment or args.punish_rounds is not None:
                    raise ValueError("--delta, --punishment and --punish-rounds need --strategies")
                out = critical_discount(game, args.target)
            elif args.target is None:
                raise ValueError("--strategies needs --target")
            else:
                names = args.strategies[0] if len(args.strategies) == 1 else args.strategies
                out = (patience_sweep(game, names, args.target, args.punishment, args.punish_rounds)
                       if args.delta is None else
                       repeated_strategies(game, names, args.target, args.delta, args.punishment, args.punish_rounds))
        except ValueError as exc:
            p.error(str(exc))
        _print_json(out)
        return
    if args.cmd == "reply":
        try:
            if not isinstance(args.history, list):
                raise ValueError("--history must be a JSON list of profiles")
            out = best_reply(game, args.against, args.history, args.target, args.delta, args.candidates,
                             args.prior, args.punishment, args.noise)
        except ValueError as exc:
            p.error(str(exc))
        _print_json(out)
        return
    rep = analyze(game)
    if args.json:
        _print_json(rep)
    else:
        if isinstance(game, Game):
            print(str(game) + "\n")
        print(to_markdown(rep))


if __name__ == "__main__":
    main()
