"""Learning dynamics: the 'process' view of the same deviation object.

- external-regret matching   -> empirical joint play approaches the CCE set
- swap-regret matching       -> approaches the CE set (Hart & Mas-Colell 2000;
                                Blum & Mansour 2007 reduction)
- fictitious play            -> converges to Nash in zero-sum, potential, 2xN games
- replicator / exp-weights   -> strictly dominated strategies die out
- logit QRE                  -> 'noisy best response' fixed points; lambda -> inf
                                approaches a Nash equilibrium (McKelvey & Palfrey 1995)

All are n-player and use full-information expected payoffs (deterministic).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .game import Game


def _uniform(game):
    return [np.full(m, 1.0 / m) for m in game.shape]


def _outer(xs):
    out = xs[0]
    for x in xs[1:]:
        out = np.multiply.outer(out, x)
    return out


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _stationary(P):
    """Stationary distribution of a row-stochastic matrix (power iteration + lstsq fallback)."""
    m = P.shape[0]
    A = np.vstack([P.T - np.eye(m), np.ones(m)])
    b = np.r_[np.zeros(m), 1.0]
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    x = np.clip(x, 0, None)
    return x / x.sum()


@dataclass
class DynamicsResult:
    joint: np.ndarray            # time-averaged joint distribution
    average: list[np.ndarray]    # time-averaged marginals
    last: list[np.ndarray]       # last iterate
    history: list[list[np.ndarray]] | None = None


def regret_matching(game: Game, iters: int = 5000, swap: bool = False, plus: bool = True,
                    record_every: int = 0) -> DynamicsResult:
    n, shape = game.n, game.shape
    xs = _uniform(game)
    R = [np.zeros((m, m)) if swap else np.zeros(m) for m in shape]
    joint = np.zeros(shape)
    avg = [np.zeros(m) for m in shape]
    hist = [] if record_every else None
    for t in range(1, iters + 1):
        joint += _outer(xs)
        for i in range(n):
            avg[i] += xs[i]
        w = [game.deviation_payoffs(i, xs) for i in range(n)]
        for i in range(n):
            if swap:
                R[i] += xs[i][:, None] * (w[i][None, :] - w[i][:, None])
            else:
                R[i] += w[i] - xs[i] @ w[i]
            if plus:
                np.maximum(R[i], 0, out=R[i])
        new = []
        for i in range(n):
            Rp = np.maximum(R[i], 0)
            if swap:
                # Internal-regret matching: P = R+/c with a COMMON normalizer c, so
                # that a stationary x makes the Blackwell condition hold exactly.
                m = shape[i]
                np.fill_diagonal(Rp, 0)
                c = Rp.sum(axis=1).max()
                if c <= 0:
                    new.append(xs[i])
                    continue
                P = Rp / (2 * c)                     # factor 2: lazy, aperiodic
                P[np.diag_indices(m)] = 1 - P.sum(axis=1)
                new.append(_stationary(P))
            else:
                s = Rp.sum()
                new.append(Rp / s if s > 0 else np.full(shape[i], 1.0 / shape[i]))
        xs = new
        if record_every and t % record_every == 0:
            hist.append([x.copy() for x in xs])
    return DynamicsResult(joint / iters, [a / iters for a in avg], xs, hist)


def fictitious_play(game: Game, iters: int = 5000) -> DynamicsResult:
    n, shape = game.n, game.shape
    counts = [np.ones(m) for m in shape]
    joint = np.zeros(shape)
    for _ in range(iters):
        beliefs = [c / c.sum() for c in counts]
        br = []
        for i in range(n):
            w = game.deviation_payoffs(i, beliefs)
            e = np.zeros(shape[i]); e[np.argmax(w)] = 1.0
            br.append(e)
        joint += _outer(br)
        for i in range(n):
            counts[i] += br[i]
    avg = [c / c.sum() for c in counts]
    return DynamicsResult(joint / iters, avg, br)


def replicator(game: Game, iters: int = 5000, step: float = 0.05, x0=None,
               record_every: int = 0) -> DynamicsResult:
    """Discrete-time replicator via multiplicative (exponential) weights."""
    xs = [np.asarray(x, float) for x in x0] if x0 is not None else _uniform(game)
    joint = np.zeros(game.shape)
    avg = [np.zeros(m) for m in game.shape]
    hist = [] if record_every else None
    for t in range(1, iters + 1):
        joint += _outer(xs)
        w = [game.deviation_payoffs(i, xs) for i in range(game.n)]
        for i in range(game.n):
            avg[i] += xs[i]
            x = xs[i] * np.exp(step * (w[i] - xs[i] @ w[i]))
            xs[i] = x / x.sum()
        if record_every and t % record_every == 0:
            hist.append([x.copy() for x in xs])
    return DynamicsResult(joint / iters, [a / iters for a in avg], xs, hist)


def logit_qre(game: Game, lam: float, x0=None, iters: int = 5000, damping: float = 0.5,
              tol: float = 1e-10) -> list[np.ndarray]:
    xs = [np.asarray(x, float) for x in x0] if x0 is not None else _uniform(game)
    for _ in range(iters):
        new = [_softmax(lam * game.deviation_payoffs(i, xs)) for i in range(game.n)]
        new = [(1 - damping) * x + damping * y for x, y in zip(xs, new)]
        if max(np.abs(a - b).max() for a, b in zip(new, xs)) < tol:
            return new
        xs = new
    return xs


def qre_path(game: Game, lambdas=None, **kw) -> list[tuple[float, list[np.ndarray]]]:
    """Follow the logit QRE branch from lambda=0 (uniform) upward with warm starts.
    The limit point selects a Nash equilibrium (the 'tracing' selection)."""
    lambdas = np.geomspace(0.01, 100, 60) if lambdas is None else lambdas
    xs, out = None, []
    for lam in lambdas:
        xs = logit_qre(game, float(lam), x0=xs, **kw)
        out.append((float(lam), [x.copy() for x in xs]))
    return out
