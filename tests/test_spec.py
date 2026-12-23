import json
import os

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.spec import SpecError, game_to_spec, load_game, spec_to_game

ROOT = os.path.dirname(os.path.dirname(__file__))


def _pd_spec():
    return game_to_spec(lib.prisoners_dilemma())


@pytest.mark.parametrize("name", sorted(lib.ALL))
def test_roundtrip_every_library_game(name):
    g = lib.ALL[name]()
    g2, ordinal = spec_to_game(game_to_spec(g))
    assert not ordinal
    assert np.array_equal(g.U, g2.U)
    assert g2.players == g.players and g2.strategies == g.strategies


def test_intervals_roundtrip_and_midpoint():
    spec = json.load(open(os.path.join(ROOT, "examples", "price_war_spec.json")))
    g, _ = spec_to_game(spec)
    assert g.has_intervals
    i = g.strategies[0].index("Match"), g.strategies[1].index("Discount")
    assert g.U[i][0] == pytest.approx(2.5) and g.U_low[i][0] == 1.5 and g.U_high[i][0] == 3.5
    g2, _ = spec_to_game(game_to_spec(g))
    assert np.array_equal(g2.U_low, g.U_low) and np.array_equal(g2.U_high, g.U_high)


def test_load_game_formats_agree():
    g = lib.prisoners_dilemma()
    A, B = g.U[..., 0].tolist(), g.U[..., 1].tolist()
    for obj in (_pd_spec(), {"payoffs": g.U.tolist()}, {"bimatrix": [A, B]}, g.U.tolist()):
        h, _ = load_game(obj)
        assert np.array_equal(h.U, g.U)


def test_legacy_payoff_json():
    g, _ = load_game(json.load(open(os.path.join(ROOT, "examples", "legacy_4x4.json"))))
    assert g.shape == (4, 4)


def test_ordinal_flag():
    s = _pd_spec(); s["scale"] = "ordinal"
    assert spec_to_game(s)[1] is True


def _broken(mutate):
    s = _pd_spec()
    mutate(s)
    return s


@pytest.mark.parametrize("mutate, msg", [
    (lambda s: s.pop("outcomes"), "missing 'outcomes'"),
    (lambda s: s["outcomes"].pop(), "missing 1 outcome"),
    (lambda s: s["outcomes"].append(dict(s["outcomes"][0])), "listed twice"),
    (lambda s: s["outcomes"][0].update(profile=["Cooperate", "Nope"]), "no strategy 'Nope'"),
    (lambda s: s["outcomes"][0].update(profile=["Cooperate"]), "one strategy per player"),
    (lambda s: s["outcomes"][0].update(payoffs=[1]), "one entry per player"),
    (lambda s: s["outcomes"][0].update(payoffs=[[3, 1], 0]), "low 3.0 > high 1.0"),
    (lambda s: s["outcomes"][0].update(payoffs=[[1, 2, 3], 0]), "[low, high]"),
    (lambda s: s["outcomes"][0].update(payoffs=["3", 0]), "expected a number"),
    (lambda s: s["outcomes"][0].update(payoffs=[True, 0]), "expected a number"),
    (lambda s: s["outcomes"][0].update(payoffs=[float("nan"), 0]), "finite"),
    (lambda s: s["outcomes"][0].update(payoffs=[float("inf"), 0]), "finite"),
    (lambda s: s.update(players=["Row"]), "at least 2 players"),
    (lambda s: s.update(players=["Row", "Col", "Third"]), "one list per player"),
    (lambda s: s.update(players=["Row", "Row"]), "unique"),
    (lambda s: s["strategies"][0].append("Cooperate"), "unique"),
    (lambda s: s["strategies"].__setitem__(0, []), "non-empty"),
    (lambda s: s.update(scale="interval"), "scale"),
])
def test_spec_errors(mutate, msg):
    with pytest.raises(SpecError) as e:
        spec_to_game(_broken(mutate))
    assert msg in str(e.value)


@pytest.mark.parametrize("obj", [
    {"payoffs": [[1, 2], [3, 4]]},        # last axis length 2 but only 1 strategy axis... shape mismatch
    {"payoffs": [1, 2]},
    {"payoffs": [[[1, float("nan")]]]},
    {"foo": 1},
    [],
    42,
    "chicken",
])
def test_load_game_rejects(obj):
    with pytest.raises(SpecError):
        load_game(obj)


def test_spec_error_is_value_error():
    assert issubclass(SpecError, ValueError)
    assert ip.SpecError is SpecError
