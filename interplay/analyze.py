"""One call that runs the whole pipeline and returns a JSON-able report,
plus a Markdown renderer. Every claim carries a certificate (dominating mix,
belief witness, equilibrium) so it can be checked independently."""
from __future__ import annotations

import numpy as np

from . import dominance as D
from . import equilibria as E
from .sensitivity import elicitation_targets, questions, robust_vs_nominal
from .game import Game
from .guide import _analyze_tree, _tree_markdown
from .tree import GameTree


def _fmt_mix(mix: dict) -> str:
    if len(mix) == 1:
        return next(iter(mix))
    return " + ".join(f"{w:.3g}·{s}" for s, w in mix.items())


def _red(r: D.Reduction) -> dict:
    return {"survivors": r.survivors, "solved": r.solved,
            "rounds": [[c.to_dict() for c in rnd] for rnd in r.rounds]}


def analyze(game: Game | GameTree, graph_limit: int = 5000, mixed_ne_limit: int = 14) -> dict:
    """The full report on a payoff table or a game tree, as a JSON-able dict; ``to_markdown`` makes
    it readable.

    For a tree, it picks the solver that fits (``solver``, ``why``), gives its ``result``, and adds
    empty threats, uncertain payoffs, play after mistakes and what a mediator could achieve, where
    they apply. ``solvers`` lists the question that each of the others answers, and if it fits."""
    if isinstance(game, GameTree):
        return _analyze_tree(game)
    g = game.nominal()
    rep: dict = {"game": {"players": g.players, "strategies": g.strategies, "shape": list(g.shape),
                          "constant_sum": E.is_constant_sum(g)}}

    strict = D.iterated_elimination(g, "strict", "mixed")
    strict_pure = D.iterated_elimination(g, "strict", "pure")
    weak = D.iterated_elimination(g, "weak", "mixed")
    rep["iesds_mixed"] = _red(strict)
    rep["iesds_pure"] = _red(strict_pure)
    rep["iterated_admissibility"] = _red(weak)
    rep["mixed_dominance_matters"] = strict.survivors != strict_pure.survivors

    eg = D.elimination_graph(g, "weak", "pure", max_states=graph_limit)
    rep["weak_elimination_orders"] = eg.summary()

    pne = E.pure_nash(g)
    rep["pure_nash"] = [g.profile_label(p) for p in pne]
    surv = [set(s) for s in weak.game.strategies]
    rep["nash_lost_by_weak_elimination"] = [
        g.profile_label(p) for p in pne
        if not all(g.label(i, s) in surv[i] for i, s in enumerate(p))]

    if g.n == 2:
        # Strict (mixed) elimination never removes a strategy used in any Nash
        # equilibrium, so enumerate supports on the reduced game and lift back.
        red = strict.game
        if sum(red.shape) <= mixed_ne_limit:
            lifted = []
            for xr, yr in E.support_enumeration(red):
                x, y = np.zeros(g.shape[0]), np.zeros(g.shape[1])
                x[red.survivors[0]], y[red.survivors[1]] = xr, yr
                lifted.append((x, y))
            rep["nash_2p"] = [{"x": {g.label(0, a): round(float(x[a]), 6) for a in np.flatnonzero(x > 1e-9)},
                               "y": {g.label(1, b): round(float(y[b]), 6) for b in np.flatnonzero(y > 1e-9)},
                               "payoffs": g.expected_payoffs([x, y]).tolist()}
                              for x, y in lifted]
            rep["nash_2p_note"] = (f"support enumeration on the {red.shape} game left after strict elimination"
                                   f" (original {g.shape})")
        rep["stackelberg_P1_leads"] = E.stackelberg(g, 0)

    for kind in ("CE", "CCE"):
        best = E.correlated_equilibrium(g, kind, "welfare")
        if best is not None:
            mu, v = best
            rep[f"{kind}_max_welfare"] = {
                "distribution": {" , ".join(g.profile_label(p)): float(mu[p])
                                 for p in zip(*np.nonzero(mu > 1e-9))},
                "payoffs": v.tolist()}
    rep["maxmin"] = {g.players[i]: float(E.maxmin(g, i)[1]) for i in range(g.n)}
    rep["pareto_pure"] = [g.profile_label(p) for p in E.pareto_pure(g)]
    rep["strategy_report"] = D.strategy_report(g)

    if game.has_intervals:
        rv = robust_vs_nominal(game)
        t = elicitation_targets(game)
        rep["robust"] = {"nominal_survivors": rv["nominal_survivors"],
                         "robust_survivors": rv["robust_survivors"],
                         "elicitation_targets": t, "questions": questions(t)}
    return rep


def to_markdown(rep: dict) -> str:
    if "tree" in rep:
        return _tree_markdown(rep)
    L = []
    G = rep["game"]
    L.append(f"# Game: {' vs '.join(G['players'])}  (shape {tuple(G['shape'])}"
             f"{', constant-sum' if G['constant_sum'] else ''})\n")

    def rounds(title, red):
        L.append(f"## {title}")
        if not red["rounds"]:
            L.append("Nothing can be eliminated.\n")
            return
        for r, rnd in enumerate(red["rounds"], 1):
            for c in rnd:
                tight = "; ".join(", ".join(f"{p}={s}" for p, s in t.items()) for t in c["tight_against"][:3])
                if c["kind"] == "strict":
                    why = (f"{_fmt_mix(c['mixture'])} does at least {c['margin']:.3g} better against "
                           f"every opponent profile ({c['by']} dominance; tightest vs {tight})")
                else:
                    sb = "; ".join(", ".join(f"{p}={s}" for p, s in t.items())
                                   for t in c["strictly_better_against"][:3])
                    why = (f"{_fmt_mix(c['mixture'])} is never worse and strictly better vs {sb} "
                           f"(weak, {c['by']})")
                L.append(f"- Round {r}: **{c['player_name']}** drops *{c['dominated']}* — {why}")
        surv = "; ".join(f"{p}: {', '.join(s)}" for p, s in red["survivors"].items())
        L.append(f"\nSurvivors → {surv}" + ("  ✅ dominance-solvable" if red["solved"] else "") + "\n")

    rounds("Iterated strict dominance (mixed dominators)", rep["iesds_mixed"])
    if rep["mixed_dominance_matters"]:
        L.append("> Pure-strategy dominance alone would stop earlier: "
                 f"{rep['iesds_pure']['survivors']}\n")
    rounds("Iterated admissibility (weak dominance, all at once)", rep["iterated_admissibility"])

    if "weak_elimination_orders" in rep:
        w = rep["weak_elimination_orders"]
        L.append("## Order dependence of weak elimination")
        L.append(f"{w['n_terminals']} distinct end state(s) across all orders "
                 f"({w['n_states']} reduced games explored"
                 + ("; search truncated, list may be incomplete" if w["truncated"] else "") + ").")
        if w["order_dependent"]:
            for t in w["terminals"]:
                L.append(f"- {t['survivors']}  via: {' → '.join(t['example_order']) or '(nothing)'}")
        L.append("")

    L.append("## Equilibria")
    L.append(f"- Pure Nash: {rep['pure_nash'] or 'none'}")
    if rep["nash_lost_by_weak_elimination"]:
        L.append(f"- ⚠️ Weak elimination discards these Nash equilibria: {rep['nash_lost_by_weak_elimination']}")
    for ne in rep.get("nash_2p", []):
        L.append(f"- Nash: x={ne['x']}, y={ne['y']} → payoffs {np.round(ne['payoffs'], 4).tolist()}")
    if "stackelberg_P1_leads" in rep:
        s = rep["stackelberg_P1_leads"]
        L.append(f"- Stackelberg ({s['leader']} commits): {s['commitment']} → follower plays "
                 f"{s['follower_response']}, leader gets {s['leader_value']:.4g}")
    for k in ("CE", "CCE"):
        if f"{k}_max_welfare" in rep:
            c = rep[f"{k}_max_welfare"]
            L.append(f"- Max-welfare {k}: {c['distribution']} → {np.round(c['payoffs'], 4).tolist()}")
    L.append(f"- Security (maxmin) values: {rep['maxmin']}")
    L.append(f"- Pareto-optimal pure profiles: {rep['pareto_pure']}\n")

    L.append("## Strategy report (margin > 0: dominated by that much; ≤ 0: distance from being dominated)")
    for r in rep["strategy_report"]:
        extra = ""
        if "belief_witness" in r:
            b = r["belief_witness"]["belief"]
            extra = f" — best response if opponents play {b}"
        L.append(f"- {r['player']}/{r['strategy']}: {r['status']}, margin {r['margin']:.3g}{extra}")

    if "robust" in rep:
        R = rep["robust"]
        L.append("\n## Payoff uncertainty")
        L.append(f"- Nominal survivors: {R['nominal_survivors']}")
        L.append(f"- Robust survivors (true for every payoff in the intervals): {R['robust_survivors']}")
        if R["questions"]:
            L.append("- Questions that would settle the gap:")
            L += [f"  {i}. {q}" for i, q in enumerate(R["questions"], 1)]
    return "\n".join(L)
