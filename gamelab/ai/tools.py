"""JSON-in / JSON-out functions shaped as LLM tools (ready to wrap in an MCP
server or any function-calling API). Division of labour:

    LLM:     story  -> GameSpec (game_spec.schema.json), and certificates -> prose
    gamelab: GameSpec -> verified conclusions with certificates + the few
             payoff questions worth asking next

The LLM never does equilibrium arithmetic itself; it narrates certificates
that a user (or a second checker) can verify line by line.
"""
from __future__ import annotations

import json

import numpy as np

from ..analyze import analyze
from ..dominance import check_dominated, iterated_elimination
from ..elicit import elicitation_targets, questions
from ..game import Game


def spec_to_game(spec: dict) -> tuple[Game, bool]:
    """Convert a GameSpec dict into a Game. Returns (game, ordinal_flag)."""
    players, strats = spec["players"], spec["strategies"]
    n, shape = len(players), tuple(len(s) for s in strats)
    U = np.full((*shape, n), np.nan)
    lo, hi = U.copy(), U.copy()
    for o in spec["outcomes"]:
        idx = tuple(strats[i].index(a) for i, a in enumerate(o["profile"]))
        for i, v in enumerate(o["payoffs"]):
            a, b = (v, v) if isinstance(v, (int, float)) else v
            lo[idx][i], hi[idx][i], U[idx][i] = a, b, (a + b) / 2
    missing = np.argwhere(np.isnan(U[..., 0]))
    if len(missing):
        prof = [tuple(strats[i][j] for i, j in enumerate(m)) for m in missing[:5]]
        raise ValueError(f"GameSpec is missing outcomes for profiles like {prof}")
    has_iv = not np.allclose(lo, hi)
    g = Game(U, players, strats, U_low=lo if has_iv else None, U_high=hi if has_iv else None)
    return g, spec.get("scale") == "ordinal"


def tool_analyze(spec: dict) -> dict:
    """Full report. For ordinal specs, mixed-strategy conclusions are dropped."""
    g, ordinal = spec_to_game(spec)
    rep = analyze(g)
    if ordinal:
        for k in ("iesds_mixed", "nash_2p", "CE_max_welfare", "CCE_max_welfare", "maxmin",
                  "stackelberg_P1_leads", "strategy_report"):
            rep.pop(k, None)
        rep["note"] = "ordinal scale: only pure-strategy dominance and pure Nash are meaningful"
    return json.loads(json.dumps(rep, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))


def tool_why_not(spec: dict, player: str, strategy: str) -> dict:
    """'Why would/wouldn't X ever play S?' -> certificate or belief witness."""
    from ..dominance import best_response_witness, dominance_margin
    g, ordinal = spec_to_game(spec)
    i = g.players.index(player); a = g.strategies[i].index(strategy)
    for kind, by in [("strict", "pure"), ("strict", "mixed"), ("weak", "pure"), ("weak", "mixed")]:
        if ordinal and by == "mixed":
            continue
        c = check_dominated(g, i, a, kind, by)
        if c:
            return {"dominated": True, "certificate": c.to_dict()}
    w = best_response_witness(g, i, a)
    return {"dominated": False, "margin": dominance_margin(g, i, a),
            "best_response_to": {" & ".join(k): v for k, v in w.belief.items()}}


def tool_next_questions(spec: dict, top: int = 5) -> dict:
    """Which uncertain payoffs, if pinned down, would change the conclusions?"""
    g, _ = spec_to_game(spec)
    t = elicitation_targets(g, top=top)
    return {"targets": t, "questions": questions(t),
            "robust_survivors": iterated_elimination(g, "strict", "mixed", robust=True).survivors}


TOOLS = {
    "analyze_game": (tool_analyze, "Run dominance, elimination-order, equilibrium and robustness analysis on a GameSpec."),
    "why_not": (tool_why_not, "Explain why a player would never play a strategy (certificate) or when they would (belief)."),
    "next_questions": (tool_next_questions, "List the few uncertain payoffs worth asking the user about."),
}
