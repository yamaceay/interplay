"""GameSpec: a readable JSON format for finite normal-form games, plus one loader
that accepts every format interplay understands.

GameSpec (schema: game_spec.schema.json)::

    {"players": ["A", "B"],
     "strategies": [["Up", "Down"], ["Left", "Right"]],
     "outcomes": [{"profile": ["Up", "Left"], "payoffs": [3, [1, 2]]}, ...],
     "scale": "cardinal" | "ordinal"}

A payoff is a number or a ``[low, high]`` interval. Interval payoffs become
``Game.U_low`` / ``Game.U_high`` with the midpoint as the nominal payoff.

``load_game`` also accepts the compact tensor format of ``Game.from_dict``
(``payoffs`` / ``bimatrix`` keys) and a bare nested-list payoff tensor.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .game import Game


class SpecError(ValueError):
    """A game description that cannot be turned into a valid game."""


def _num(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SpecError(f"{where}: expected a number, got {v!r}")
    if not math.isfinite(v):
        raise SpecError(f"{where}: payoff must be finite, got {v!r}")
    return float(v)


def _names(seq: Any, where: str) -> list[str]:
    if not isinstance(seq, list) or not seq:
        raise SpecError(f"{where}: expected a non-empty list of names")
    if not all(isinstance(x, str) and x for x in seq):
        raise SpecError(f"{where}: every name must be a non-empty string")
    if len(set(seq)) != len(seq):
        raise SpecError(f"{where}: names must be unique, got {seq}")
    return list(seq)


def spec_to_game(spec: dict) -> tuple[Game, bool]:
    """GameSpec dict -> (Game, ordinal_flag). Raises SpecError with a precise message."""
    if not isinstance(spec, dict):
        raise SpecError("GameSpec must be a JSON object")
    for key in ("players", "strategies", "outcomes"):
        if key not in spec:
            raise SpecError(f"GameSpec is missing '{key}'")
    players = _names(spec["players"], "players")
    if len(players) < 2:
        raise SpecError("a game needs at least 2 players")
    strats_raw = spec["strategies"]
    if not isinstance(strats_raw, list) or len(strats_raw) != len(players):
        raise SpecError(f"'strategies' must have one list per player ({len(players)})")
    strats = [_names(s, f"strategies of {p}") for p, s in zip(players, strats_raw)]
    scale = spec.get("scale", "cardinal")
    if scale not in ("cardinal", "ordinal"):
        raise SpecError(f"scale must be 'cardinal' or 'ordinal', got {scale!r}")

    n, shape = len(players), tuple(len(s) for s in strats)
    lo = np.full((*shape, n), np.nan)
    hi = lo.copy()
    index = [{name: j for j, name in enumerate(s)} for s in strats]
    outcomes = spec["outcomes"]
    if not isinstance(outcomes, list):
        raise SpecError("'outcomes' must be a list")
    for k, o in enumerate(outcomes):
        where = f"outcomes[{k}]"
        if not isinstance(o, dict) or "profile" not in o or "payoffs" not in o:
            raise SpecError(f"{where}: needs 'profile' and 'payoffs'")
        prof, pays = o["profile"], o["payoffs"]
        if not isinstance(prof, list) or len(prof) != n:
            raise SpecError(f"{where}: profile needs one strategy per player ({n})")
        if not isinstance(pays, list) or len(pays) != n:
            raise SpecError(f"{where}: payoffs needs one entry per player ({n})")
        try:
            idx = tuple(index[i][a] for i, a in enumerate(prof))
        except (KeyError, TypeError):
            bad = next(f"{players[i]} has no strategy {a!r}" for i, a in enumerate(prof)
                       if not isinstance(a, str) or a not in index[i])
            raise SpecError(f"{where}: {bad}") from None
        if not np.isnan(lo[idx][0]):
            raise SpecError(f"{where}: profile {prof} is listed twice")
        for i, v in enumerate(pays):
            w = f"{where}.payoffs[{i}]"
            if isinstance(v, list):
                if len(v) != 2:
                    raise SpecError(f"{w}: an interval is [low, high]")
                a, b = _num(v[0], w), _num(v[1], w)
                if a > b:
                    raise SpecError(f"{w}: low {a} > high {b}")
            else:
                a = b = _num(v, w)
            lo[idx][i], hi[idx][i] = a, b
    missing = np.argwhere(np.isnan(lo[..., 0]))
    if len(missing):
        prof = [list(strats[i][j] for i, j in enumerate(m)) for m in missing[:5]]
        raise SpecError(f"GameSpec is missing {len(missing)} outcome(s), e.g. {prof}")
    U = (lo + hi) / 2
    has_iv = not np.array_equal(lo, hi)
    g = Game(U, players, strats, U_low=lo if has_iv else None, U_high=hi if has_iv else None)
    return g, scale == "ordinal"


def game_to_spec(game: Game) -> dict:
    """Game -> GameSpec dict (intervals where the game has them)."""
    outcomes = []
    for prof in np.ndindex(*game.shape):
        if game.has_intervals:
            pays = [float(game.U[prof][i]) if game.U_low[prof][i] == game.U_high[prof][i]
                    else [float(game.U_low[prof][i]), float(game.U_high[prof][i])]
                    for i in range(game.n)]
        else:
            pays = [float(x) for x in game.U[prof]]
        outcomes.append({"profile": list(game.profile_label(prof)), "payoffs": pays})
    return {"players": list(game.players), "strategies": [list(s) for s in game.strategies],
            "outcomes": outcomes}


def load_game(obj: Any) -> tuple[Game, bool]:
    """Accept a GameSpec, a compact ``Game.from_dict`` dict, or a legacy nested list.
    Returns (game, ordinal_flag)."""
    if isinstance(obj, dict) and "outcomes" in obj:
        return spec_to_game(obj)
    if isinstance(obj, (dict, list)):
        try:
            g = Game.from_dict(obj)
        except (ValueError, TypeError, KeyError) as e:
            raise SpecError(f"cannot read game: {e}") from None
        if not np.all(np.isfinite(g.U)):
            raise SpecError("payoffs must be finite numbers")
        if g.n < 2:
            raise SpecError("a game needs at least 2 players")
        if len(g.players) != g.n or [len(s) for s in g.strategies] != list(g.shape):
            raise SpecError("players/strategies do not match the payoff tensor shape")
        return g, isinstance(obj, dict) and obj.get("scale") == "ordinal"
    raise SpecError("a game must be a JSON object (GameSpec or {'payoffs': ...}) or a nested list")
