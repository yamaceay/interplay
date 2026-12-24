"""The ansatz: everything is a statement about *deviation gains*.

For player i, pure strategies a, b and an opponent profile k (flattened s_-i):

    D_i[a -> b](k) = u_i(b, k) - u_i(a, k)

All the solution concepts in this package are linear (or bilinear) conditions
on this one object, quantified differently:

  object being tested       | quantifier over k            | condition
  --------------------------|------------------------------|-------------------------------
  a strictly dominated      | exists q, for ALL k          | sum_b q_b D[a->b](k) > 0
  a weakly dominated        | exists q, for ALL k (+ one >)| sum_b q_b D[a->b](k) >= 0
  a never-best-response     | for ALL beliefs mu over k    | exists b: E_mu D[a->b] > 0
  a best response to mu     | expectation under mu         | E_mu D[a->b] <= 0 for all b
  CCE  (joint sigma)        | expectation under sigma      | E_sigma D[s_i->b] <= eps  for all i,b
  CE   (joint sigma)        | conditional on recommendation| sum_k sigma(a,k) D[a->b](k) <= eps for all i,a,b
  Nash (product sigma)      | as CE, sigma = x_1 x ... x_n | (bilinear -> not an LP)

Rows 1 and 3 are LP duals of each other (Pearce's lemma): the dominance margin
equals minus the best-response slack. Rows 5-7 form the Phi-equilibrium
hierarchy (Greenwald & Jafari): CCE = external deviations, CE = swap
deviations, Nash = CE restricted to product distributions. No-external-regret
learning converges (in empirical frequency) to CCE, no-swap-regret to CE.

Other modules keep the conditions and change the payoffs in D: traits add theta times the
others' payoffs or subtract envy and guilt (linear in each), private types average D over beliefs (linear in a
probability), and repeated games add discounted continuation values (polynomial in delta).
That is why their sweeps can find thresholds exactly.

This module provides the gain tensors and a thin LP wrapper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from .game import Game

TOL = 1e-9


def gains(game: Game, i: int, U: np.ndarray | None = None) -> np.ndarray:
    """D[a, b, k] = u_i(b, k) - u_i(a, k), shape (m_i, m_i, K)."""
    M = game.payoff_matrix(i, U)
    return M[None, :, :] - M[:, None, :]


def gains_joint(game: Game, i: int) -> np.ndarray:
    """Deviation gains laid out over the *joint* profile space.

    Returns G of shape (m_i, *game.shape): G[b][s] = u_i(b, s_-i) - u_i(s_i, s_-i).
    Used for CCE constraints: E_sigma[G[b]] <= eps.
    """
    Ui = game.U[..., i]
    out = np.empty((game.shape[i], *game.shape))
    for b in range(game.shape[i]):
        dev = np.take(Ui, [b], axis=i)            # u_i(b, s_-i), broadcast along axis i
        out[b] = np.broadcast_to(dev, game.shape) - Ui
    return out


@dataclass
class LPResult:
    ok: bool
    x: np.ndarray | None
    value: float | None
    status: str


def lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, maximize=False) -> LPResult:
    c = np.asarray(c, float)
    res = linprog(-c if maximize else c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if res.status != 0:
        return LPResult(False, None, None, res.message)
    val = -res.fun if maximize else res.fun
    return LPResult(True, res.x, float(val), res.message)
