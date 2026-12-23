"""Payoff uncertainty: robust dominance and sensitivity analysis.

Payoffs are rarely known exactly. Every payoff may be an interval [low, high]:

  * `robust_vs_nominal`: which dominance conclusions hold for *every* payoff in
    the box, and which hold only at the nominal (midpoint) payoffs;
  * `elicitation_targets`: for each fragile conclusion, the payoff cells whose
    uncertainty breaks it, how much it must shrink, and the threshold value
    that settles it. Sorted cheapest-to-settle first;
  * `questions`: the same targets phrased as plain-language questions, so a
    modeller knows which few numbers are worth pinning down.
"""
from __future__ import annotations

import numpy as np

from .dominance import Kind, By, iterated_elimination
from .game import Game


def robust_vs_nominal(game: Game, kind: Kind = "strict", by: By = "mixed") -> dict:
    nom = iterated_elimination(game.nominal(), kind, by)
    rob = iterated_elimination(game, kind, by, robust=True)
    return {"nominal_survivors": nom.survivors, "robust_survivors": rob.survivors,
            "nominal": nom, "robust": rob}


def elicitation_targets(game: Game, kind: Kind = "strict", by: By = "mixed", top: int = 10) -> list[dict]:
    """Walk the *nominal* elimination; for every step that is not robust, list
    the payoff cells whose uncertainty breaks it.

    For a certificate (dominator mix q against strategy a of player i), the
    worst-case gain at opponent profile k is
        g(k) = sum_b q_b * low[b,k] - high[a,k].
    Every k with g(k) <= 0 is a failure; `needed` = -g(k) + tiny is how much the
    combined uncertainty in those cells must shrink."""
    if not game.has_intervals:
        return []
    out = []
    nom = iterated_elimination(game, kind, by)     # nominal uses game.U
    g = game
    for rnd in nom.rounds:
        keep = [list(range(m)) for m in g.shape]
        for cert in rnd:
            i = cert.player
            a = g.strategies[i].index(cert.dominated)
            q = np.zeros(g.shape[i])
            for lab, w in cert.mixture.items():
                q[g.strategies[i].index(lab)] = w
            L, H = g.payoff_matrix(i, g.U_low), g.payoff_matrix(i, g.U_high)
            worst = L.T @ q - H[a]
            for k in np.flatnonzero(worst <= 1e-12):
                opp = g.opponent_label(i, int(k))
                cells = [{"player": g.players[i], "own": g.label(i, a), "vs": opp,
                          "interval": [float(L[a, k]), float(H[a, k])], "role": "dominated"}]
                for b in np.flatnonzero(q > 1e-12):
                    cells.append({"player": g.players[i], "own": g.label(i, b), "vs": opp,
                                  "interval": [float(L[b, k]), float(H[b, k])], "role": "dominator"})
                out.append({"conclusion": f"{g.players[i]} never plays {cert.dominated}",
                            "dominator": cert.mixture, "needed": float(-worst[k]),
                            # if only the dominated cell is pinned down: conclusion holds iff value < this
                            "threshold": float(L[:, k] @ q),
                            "cells": cells})
            keep[i].remove(a)
        g = g.restrict(keep)
    out.sort(key=lambda d: d["needed"])            # cheapest to settle first
    return out[:top]


def questions(targets: list[dict]) -> list[str]:
    """Plain-language questions, one per uncertain payoff cell that matters."""
    seen, qs = set(), []
    for t in targets:
        for c in t["cells"]:
            key = (c["player"], c["own"], tuple(sorted(c["vs"].items())))
            if key in seen or c["interval"][0] == c["interval"][1]:
                continue
            seen.add(key)
            vs = ", ".join(f"{p} plays {s}" for p, s in c["vs"].items())
            lo, hi = c["interval"]
            hint = (f" If it is below {t['threshold']:g}, then '{t['conclusion']}' holds for sure."
                    if c["role"] == "dominated" and lo < t["threshold"] <= hi else "")
            qs.append(f"How good is it for {c['player']} to play {c['own']} when {vs}? "
                      f"(currently somewhere in [{lo:g}, {hi:g}].{hint})")
    return qs
