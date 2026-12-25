"""One way to say how good a plan for a game tree is, whichever solver found it.

Every kind of equilibrium is a promise: *nobody gains by deviating*. They differ only in which
deviations count. So every tree solver returns a ``proof``:

  * ``equilibrium``: the kind, and ``rules_out``: the deviations that were checked;
  * ``could_gain``: the most each player could still gain that way, and ``most``, the largest;
  * ``share``: ``most`` as a share of the payoff range, to compare different games;
  * ``exact``: True if ``most`` is 0 up to rounding. Otherwise the plan is an approximation;
  * ``weak_point``: where the largest gain is, if the solver knows.

Subgame perfection is checked one part of the tree at a time, with the rest going as planned. That
gain is 0 exactly if nobody can gain at all, but deviating in several parts at once may add up to more.

The numbers come from a separate pass through the tree, not from the solver's own word.
"""
from __future__ import annotations

import numpy as np

KINDS = {
    "Nash": "switching to any other plan at the start",
    "subgame perfect": "switching plans in any part of the tree that is a game of its own",
    "extensive-form perfect": "changing what to do in any single situation, once there, if everybody slips now and then",
    "quasi-perfect": "changing what to do from any situation on, once there, if only the others slip now and then",
    "extensive-form correlated": "following the advice up to any point and then doing anything else",
    "coarse correlated": "ignoring the advice from the start",
}


def _proof(tree, equilibrium: str, could_gain, weak_point: dict | None = None) -> dict:
    could = [max(float(g), 0.0) for g in could_gain]
    most, U = max(could, default=0.0), tree.U[[x.last == k for k, x in enumerate(tree.nodes)]]
    spread = float(np.ptp(U, axis=0).max())
    exact = most <= 1e-6 * max(1.0, float(np.abs(U).max()))
    return {"equilibrium": equilibrium, "rules_out": KINDS[equilibrium], "could_gain": dict(zip(tree.players, could)),
            "most": most, "share": most / spread if spread else 0.0, "exact": exact,
            **({"weak_point": weak_point} if weak_point and not exact else {})}
