"""Which solver for which tree? ``analyze(tree)`` looks at the tree, picks one, runs it, and
says what the others would answer.
"""
from __future__ import annotations

import numpy as np

from .counterfactual import cfr
from .mediator import MAX_JOINT, mediator
from .mistakes import trembling_hand
from .ranges import possible_play
from .sequence import MAX_LEMKE, solve_zero_sum
from .tree import CHANCE, END, MAX_CELLS, MAX_PLANS, GameTree, _empty, _own_games, _perfect, _Solver

EASY = 50        # joint plans up to which listing every equilibrium of a zero-sum part is worth it


def _facts(tree: GameTree) -> dict:
    """What decides which solver fits."""
    ends = [k for k, x in enumerate(tree.nodes) if x.player == END]
    sums = tree.U[ends].sum(1)
    starts = _own_games(tree)
    part = np.zeros(len(tree.nodes), int)                         # which game of its own a node belongs to
    for k, x in enumerate(tree.nodes):
        part[k] = k if starts[k] or k == 0 else part[x.parent]
    inside: dict = {}
    for q, info in enumerate(tree.infos):
        inside.setdefault(part[info.nodes[0]], []).append(q)
    parts = [_size(tree, qs) for qs in inside.values()]
    whole = _size(tree, range(len(tree.infos)))
    return {"players": list(tree.players), "nodes": len(tree.nodes), "ends": len(ends), "situations": len(tree.infos),
            "luck": any(x.player == CHANCE for x in tree.nodes), "hidden_moves": not tree.perfect_information,
            "zero_sum": tree.n == 2 and bool(np.ptp(sums) <= 1e-9 * max(1.0, float(np.abs(tree.U).max()))),
            "ranges": tree.has_ranges, "joint_plans": whole["joint"],
            "largest_part": max(parts, key=lambda p: p["joint"], default=whole), "_rows": whole["rows"], "_parts": parts}


def _size(tree, situations) -> dict:
    """Joint plans (counting only situations that a plan itself can lead to) of these situations."""
    situations, below, plans = set(situations), {}, {}
    for q in sorted(situations, key=lambda q: -len(tree.infos[q].before)):
        info = tree.infos[q]
        many = sum(below.get((q, a), 1) for a in range(len(info.actions)))
        up = info.before[-1] if info.before and info.before[-1][0] in situations else ("start", info.player)
        below[up] = below.get(up, 1) * many
    movers = {tree.infos[q].player for q in situations}
    joint = 1
    for i in movers:
        plans[i] = below[("start", i)]
        joint *= plans[i]
    moves = sum(len(tree.infos[q].actions) for q in situations)
    return {"situations": len(situations), "movers": len(movers), "joint": joint, "most_plans": max(plans.values(), default=1),
            "rows": 6 + moves + 2 * len(situations)}


def _solvers(tree, f, max_rows=MAX_LEMKE) -> tuple[str, str, list[dict]]:
    """(the one to start with, why, all of them with their question and whether they fit)"""
    def solvable(p):
        table = p["joint"] <= MAX_CELLS and p["most_plans"] <= MAX_PLANS
        return p["situations"] == 1 or table or (p["movers"] <= 2 and (f["zero_sum"] or p["rows"] <= max_rows))
    two, hidden = tree.n == 2, f["hidden_moves"]
    perfect = all(map(solvable, f["_parts"]))
    fine = f["zero_sum"] or f["_rows"] <= max_rows
    big = f"{f['joint_plans']:.3g}" if f["joint_plans"] > 10 ** 6 else str(f["joint_plans"])
    rows = [
        ("subgame_perfect", "What happens if nobody believes empty threats?", perfect,
         "nothing is hidden, so backward induction solves it" if not hidden else
         "its parts are small enough" if perfect else "a part with hidden moves is too large for exact methods"),
        ("solve_zero_sum", "What can each player guarantee?", f["zero_sum"],
         "two players, and one wins what the other loses" if f["zero_sum"] else
         "needs two players whose payoffs always add up to the same number"),
        ("trembling_hand", "What if somebody makes a mistake?", two and fine,
         "needs exactly two players" if not two else "too large, as it is not zero-sum" if not fine else
         "also covers situations inside hidden parts" if hidden else "nothing is hidden, so subgame_perfect already covers mistakes"),
        ("cfr", "What is a good plan, roughly?", True,
         "fits every tree; " + ("the exact methods don't fit here" if not (perfect or f["zero_sum"]) else "but an exact method fits too")),
        ("possible_play", "What can happen if payoffs are uncertain?", not hidden and f["ranges"],
         "needs a tree in which nothing is hidden" if hidden else
         "some payoffs are ranges" if f["ranges"] else "all payoffs here are single numbers"),
        ("tree_sweep", "At which level of kindness, envy or guilt does play change?", not hidden,
         "needs a tree in which nothing is hidden" if hidden else "nothing is hidden"),
        ("mediator", "What could private advice achieve?", f["joint_plans"] <= MAX_JOINT,
         f"{big} joint plans; the limit is {MAX_JOINT}"),
        ("learn_mediator", "What is advice that everybody wants to follow, roughly?", True,
         "fits every tree" + ("; but mediator finds the best one" if f["joint_plans"] <= MAX_JOINT else "")),
    ]
    if hidden and f["zero_sum"] and f["largest_part"]["joint"] > EASY:
        first = "solve_zero_sum", "moves are hidden, but one player wins what the other loses: all optimal plans are worth the same, so one is enough"
    elif perfect:
        first = "subgame_perfect", "nothing is hidden, so backward induction finds every credible plan" if not hidden else \
            "moves are hidden, but every part that is a game of its own is small enough for exact methods"
    else:
        first = "cfr", "a part with hidden moves is too large for exact methods, so plans are learned, with proof of how good they are"
    return *first, [{"solver": n, "question": q, "fits": bool(ok), "why": why} for n, q, ok, why in rows]


def _analyze_tree(tree: GameTree, max_rows: int | None = None, rounds: int = 2000) -> dict:
    f = _facts(tree)
    name, why, solvers = _solvers(tree, f, max_rows or MAX_LEMKE)
    out: dict = {"tree": {k: v for k, v in f.items() if k[0] != "_" and k != "largest_part"}, "solver": name, "why": why}
    notes: list = []
    if name == "subgame_perfect":
        try:
            s = _Solver(tree, 14, max_rows)
            result = _perfect(tree, s)
            notes += result.pop("notes", [])
            if result["equilibria"]:
                out["result"] = result
                try:
                    out["empty_threats"] = _empty(tree, s)
                except ValueError as e:
                    notes.append(f"empty threats were not searched: {e}")
            else:
                why = "subgame_perfect found nothing (see the notes), so plans are learned"
        except ValueError as e:
            why = f"the exact methods failed ({e}), so plans are learned"
        if "result" not in out:
            name = "cfr"
            out.update(solver=name, why=why)
    if name != "subgame_perfect":
        result = solve_zero_sum(tree) if name == "solve_zero_sum" else cfr(tree, rounds)
        notes += result.pop("notes", [])
        out["result"] = result
    if tree.has_ranges and tree.perfect_information:
        out["possible_play"] = possible_play(tree)
    fits = {s["solver"]: s["fits"] for s in solvers}
    if f["hidden_moves"] and fits["trembling_hand"]:
        for slip in (0.001, 0.01):
            try:
                careful = trembling_hand(tree, slip)
            except ValueError as e:
                failed = f"play after mistakes was not solved: {e}"
                continue
            careful.pop("notes", None)
            out["after_mistakes"] = careful
            break
        else:
            notes.append(failed)
    if tree.n > 1 and fits["mediator"] and f["hidden_moves"]:     # if nothing is hidden, there is nothing to advise in secret
        try:
            best = mediator(tree)
            out["mediator"] = {k: v for k, v in best.items() if k in ("payoffs", "adjusted_payoffs", "advice", "proof")}
        except (ValueError, RuntimeError) as e:
            notes.append(f"the mediator was left out: {e}")
    out["solvers"] = solvers
    for some in [out["result"], *out["result"].get("equilibria", ())]:
        if len(some.get("outcomes", ())) > 100:
            del some["outcomes"]
    if notes:
        out["notes"] = list(dict.fromkeys(notes))
    return out


# ---------------------------------------------------------------- markdown
def _tree_markdown(rep: dict) -> str:
    t, r, L = rep["tree"], rep["result"], []
    kind = [*(["luck"] * t["luck"]), "hidden moves" if t["hidden_moves"] else "nothing hidden", *(["zero-sum"] * t["zero_sum"]),
            *(["some payoffs are ranges"] * t["ranges"])]
    L += [f"# Game tree: {' vs '.join(t['players'])}  ({t['situations']} situations, {t['ends']} ends; {', '.join(kind)})\n",
          f"Solved with `{rep['solver']}`: {rep['why']}.\n"]
    found = r.get("equilibria", [r])
    L.append("## Plans" if rep["solver"] != "subgame_perfect" else f"## Equilibria ({len(found)}{'+' if r.get('truncated') else ''})")
    shown, same = _one_per_payoff(found)
    for e, more in list(zip(shown, same))[:5]:
        L += _plan_lines(e, more)
        if "robust" in e:
            L.append("  - holds for every payoff in the ranges" if e["robust"] else
                     f"  - not for every payoff in the ranges: {_weak(e['weak_point'])}")
    if len(shown) > 5:
        L.append(f"- … and {len(shown) - 5} more with other payoffs")
    if rep.get("empty_threats"):
        L.append("\n## Threats nobody should believe")
        for e in rep["empty_threats"][:5]:
            w = e.get("weak_point")
            L.append(f"- {', '.join(e['profile'])}" + (f": {w['player']} says *{w['says']}* ({w['at']}) but would do "
                                                       f"*{w['would_do']}*, which is worth {w['could_gain']:.4g} more" if w else ""))
    if "possible_play" in rep:
        p = rep["possible_play"]
        L.append("\n## Payoff uncertainty")
        for who, moves in p["moves"].items():
            L += [f"- {who} ({at}): " + (f"certainly {m['certain']}" if m["certain"] else "open: " + " or ".join(m["possible"])) for at, m in moves.items()]
        if p["questions"]:
            L += ["- Questions that would settle it:", *(f"  {i}. {q}" for i, q in enumerate(p["questions"], 1))]
    if "after_mistakes" in rep:
        L.append(f"\n## If everybody slips now and then (each action with probability {rep['after_mistakes']['slip']:g})")
        for e, more in list(zip(*_one_per_payoff(rep["after_mistakes"]["equilibria"])))[:3]:
            L += _plan_lines(e, more)
    if "mediator" in rep:
        m = rep["mediator"]
        L += ["\n## With a mediator", f"- Best total with private advice: {_pay(m)}", f"  - {_proof_line(m['proof'])}"]
    L.append("\n## Other questions, other solvers")
    L += [f"- `{s['solver']}` {'✓' if s['fits'] else '✗'} {s['question']} ({s['why']})" for s in rep["solvers"] if s["solver"] != rep["solver"]]
    if "notes" in rep:
        L += ["\n## Notes", *(f"- {n}" for n in rep["notes"])]
    return "\n".join(L)


def _pay(e):
    return ", ".join(f"{p} {v:.4g}" for p, v in e["payoffs"].items())


def _one_per_payoff(equilibria):
    """The first equilibrium for each payoff, and how many others share it."""
    seen: dict = {}
    for e in equilibria:
        seen.setdefault(_pay(e), []).append(e)
    return [some[0] for some in seen.values()], [len(some) - 1 for some in seen.values()]


def _plan_lines(e, more=0):
    plans = {who: mine for who, mine in e["plan"].items() if mine}
    size = sum(map(len, plans.values()))
    if size > 16:
        said = [f"  - a plan for {size} situations (see the JSON output)"]
    else:
        said = [f"  - {who}: " + "; ".join(f"{at}: " + (a if isinstance(a, str) else " / ".join(f"{b} {p:.0%}" for b, p in a.items()))
                                           for at, a in mine.items()) for who, mine in plans.items()]
    return [f"- **{_pay(e)}**" + (f" ({more} more with the same payoffs)" if more else ""), *said, f"  - {_proof_line(e['proof'])}"]


def _weak(w):
    return f"{w['player']} could gain up to {w['could_gain']:.4g} ({w['at']})"


def _proof_line(p):
    if p["exact"]:
        return f"proof ({p['equilibrium']}): nobody gains by {p['rules_out']}"
    return f"proof ({p['equilibrium']}, approximate): at most {p['most']:.2g} ({p['share']:.2%} of the payoff range) can be gained by {p['rules_out']}"
