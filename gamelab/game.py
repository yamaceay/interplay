"""Core representation: a finite n-player normal-form game.

Convention (kept from the original st.py): the payoff tensor ``U`` has shape
``(m_1, ..., m_n, n)`` and ``U[s_1, ..., s_n, i]`` is player i's payoff at the
pure profile ``(s_1, ..., s_n)``.

A ``Game`` never loses track of original strategy labels: restricting to a
sub-game keeps an index map back to the full game (this was the main bug in
st.py, where indices were re-numbered after every deletion).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np


@dataclass
class Game:
    U: np.ndarray
    players: list[str] = field(default_factory=list)
    strategies: list[list[str]] = field(default_factory=list)
    # survivors[i] = original indices (into the root game) of player i's strategies
    survivors: list[np.ndarray] = field(default_factory=list)
    # optional interval uncertainty: U_low <= true payoff <= U_high
    U_low: np.ndarray | None = None
    U_high: np.ndarray | None = None

    def __post_init__(self):
        self.U = np.asarray(self.U, dtype=float)
        *shape, n = self.U.shape
        if n != len(shape):
            raise ValueError(
                f"payoff tensor has {len(shape)} strategy axes but last axis has length {n}; "
                "expected shape (m_1, ..., m_n, n)")
        if not self.players:
            self.players = [f"P{i + 1}" for i in range(n)]
        if not self.strategies:
            self.strategies = [[f"s{j}" for j in range(m)] for m in shape]
        if not self.survivors:
            self.survivors = [np.arange(m) for m in shape]
        for arr_name in ("U_low", "U_high"):
            arr = getattr(self, arr_name)
            if arr is not None:
                arr = np.asarray(arr, dtype=float)
                if arr.shape != self.U.shape:
                    raise ValueError(f"{arr_name} shape {arr.shape} != U shape {self.U.shape}")
                setattr(self, arr_name, arr)
        if self.U_low is not None and np.any(self.U_low > self.U_high + 1e-12):
            raise ValueError("U_low must be <= U_high elementwise")

    # ------------------------------------------------------------------ basics
    @property
    def n(self) -> int:
        return self.U.ndim - 1

    @property
    def shape(self) -> tuple[int, ...]:
        return self.U.shape[:-1]

    @property
    def has_intervals(self) -> bool:
        return self.U_low is not None

    def label(self, player: int, local_idx: int) -> str:
        return self.strategies[player][local_idx]

    def profile_label(self, profile: Sequence[int]) -> tuple[str, ...]:
        return tuple(self.strategies[i][s] for i, s in enumerate(profile))

    def payoff_matrix(self, i: int, U: np.ndarray | None = None) -> np.ndarray:
        """Player i's payoffs as a matrix of shape (m_i, K): rows = own strategy,
        columns = flattened opponent profiles (in the order of ``opponent_profiles``)."""
        U = self.U if U is None else U
        Ui = np.moveaxis(U[..., i], i, 0)
        return Ui.reshape(Ui.shape[0], -1)

    def opponent_profiles(self, i: int) -> list[tuple[int, ...]]:
        shp = [m for j, m in enumerate(self.shape) if j != i]
        return [tuple(x) for x in np.ndindex(*shp)] if shp else [()]

    def opponent_label(self, i: int, k: int) -> dict[str, str]:
        prof = self.opponent_profiles(i)[k]
        others = [j for j in range(self.n) if j != i]
        return {self.players[j]: self.strategies[j][s] for j, s in zip(others, prof)}

    # ------------------------------------------------------------- transforms
    def restrict(self, keep: Sequence[Iterable[int]]) -> "Game":
        """Sub-game keeping local indices ``keep[i]`` for each player i."""
        keep = [np.array(sorted(set(k)), dtype=int) for k in keep]
        idx = np.ix_(*keep, np.arange(self.n))
        sub = lambda A: None if A is None else A[idx]
        return Game(
            U=self.U[idx],
            players=list(self.players),
            strategies=[[self.strategies[i][j] for j in keep[i]] for i in range(self.n)],
            survivors=[self.survivors[i][keep[i]] for i in range(self.n)],
            U_low=sub(self.U_low), U_high=sub(self.U_high),
        )

    def nominal(self) -> "Game":
        """Drop interval information."""
        return Game(self.U, list(self.players), [list(s) for s in self.strategies],
                    [s.copy() for s in self.survivors])

    def ordinalize(self) -> "Game":
        """Replace each player's payoffs by their ranks (ties share a rank).
        Pure-strategy dominance is invariant under this; mixed dominance is not."""
        V = np.empty_like(self.U)
        for i in range(self.n):
            _, inv = np.unique(self.U[..., i], return_inverse=True)
            V[..., i] = inv.reshape(self.shape)
        return Game(V, list(self.players), [list(s) for s in self.strategies],
                    [s.copy() for s in self.survivors])

    def expected_payoffs(self, sigma: Sequence[np.ndarray]) -> np.ndarray:
        """Expected payoff vector for a mixed profile (list of distributions)."""
        T = self.U
        for i in reversed(range(self.n)):
            T = np.tensordot(T, np.asarray(sigma[i], float), axes=([i], [0]))
        return T

    def deviation_payoffs(self, i: int, sigma: Sequence[np.ndarray]) -> np.ndarray:
        """u_i(b, sigma_-i) for every pure b of player i."""
        T = np.moveaxis(self.U[..., i], i, 0)
        others = [j for j in range(self.n) if j != i]
        for j in reversed(others):
            T = np.tensordot(T, np.asarray(sigma[j], float), axes=([1 + others.index(j)], [0]))
        return T

    def joint_expected(self, mu: np.ndarray) -> np.ndarray:
        """Expected payoffs under a joint (correlated) distribution mu of shape self.shape."""
        return np.tensordot(mu, self.U, axes=(list(range(self.n)), list(range(self.n))))

    # ------------------------------------------------------------------- I/O
    @classmethod
    def from_bimatrix(cls, A, B=None, **kw) -> "Game":
        A = np.asarray(A, float)
        B = -A if B is None else np.asarray(B, float)
        return cls(np.stack([A, B], axis=-1), **kw)

    @classmethod
    def random(cls, shape: Sequence[int], low=-6, high=6, integer=True, seed=None) -> "Game":
        rng = np.random.default_rng(seed)
        size = (*shape, len(shape))
        U = rng.integers(low, high, size=size) if integer else rng.uniform(low, high, size=size)
        return cls(U)

    @classmethod
    def from_dict(cls, d) -> "Game":
        if isinstance(d, list):          # legacy st.py format: bare nested list
            return cls(np.asarray(d, float))
        kw = dict(players=d.get("players", []), strategies=d.get("strategies", []))
        if "payoffs" in d:
            U = np.asarray(d["payoffs"], float)
        elif "bimatrix" in d:
            A, B = d["bimatrix"]
            U = np.stack([np.asarray(A, float), np.asarray(B, float)], -1)
        else:
            raise ValueError("game dict needs 'payoffs' or 'bimatrix'")
        if "payoffs_low" in d or "payoffs_high" in d:
            kw["U_low"] = np.asarray(d.get("payoffs_low", U), float)
            kw["U_high"] = np.asarray(d.get("payoffs_high", U), float)
        return cls(U, **kw)

    @classmethod
    def load(cls, path: str) -> "Game":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict:
        d = {"players": self.players, "strategies": self.strategies, "payoffs": self.U.tolist()}
        if self.has_intervals:
            d["payoffs_low"] = self.U_low.tolist()
            d["payoffs_high"] = self.U_high.tolist()
        return d

    def __str__(self) -> str:
        if self.n == 2:
            m1, m2 = self.shape
            w = max(len(s) for s in self.strategies[1] + self.strategies[0]) + 2
            cells = [[f"{self.U[a, b, 0] + 0.0:g},{self.U[a, b, 1] + 0.0:g}" for b in range(m2)] for a in range(m1)]
            w = max(w, max(len(c) for r in cells for c in r) + 2)
            head = " " * w + "".join(s.center(w) for s in self.strategies[1])
            rows = [self.strategies[0][a].ljust(w) + "".join(c.center(w) for c in cells[a]) for a in range(m1)]
            return f"{self.players[0]} (rows) vs {self.players[1]} (cols)\n" + "\n".join([head, *rows])
        lines = [f"{self.n}-player game, shape {self.shape}"]
        for prof in np.ndindex(*self.shape):
            lines.append(f"  {self.profile_label(prof)} -> {tuple(float(x) for x in self.U[prof])}")
        return "\n".join(lines)
