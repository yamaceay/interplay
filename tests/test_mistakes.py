"""The trembling hand, checked situation by situation on the nested description."""
import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from test_sequence import zero_sum
from test_tree import below, flat, label, small, value


def hidden_threat():
    """Bob knows that Ann came in, but not how. Whatever she did, 'fight' is worse for him."""
    def bob(share, fight):
        return {"player": "Bob", "info": "Ann came in", "actions": {"share": {"payoffs": share}, "fight": {"payoffs": fight}}}
    return ip.load_tree({"players": ["Ann", "Bob"], "root": {"player": "Ann", "actions": {
        "out": {"payoffs": [2, 5]}, "loud": bob([3, 2], [0, 1]), "quiet": bob([4, 1], [0, 0])}}})


def reach(x, plan, where, path=()):
    """Probability that play gets to the situation ``where``."""
    if "payoffs" in x:
        return 0.0
    if "player" in x and label(x, path) == where:
        return 1.0
    odds = {a: b["prob"] for a, b in x["chance"].items()} if "chance" in x else plan[label(x, path)]
    return sum(odds[a] * reach(y, plan, where, (*path, a)) for a, y in below(x))


def test_empty_threat_behind_hidden_moves():
    tree = hidden_threat()
    believed = {e["payoffs"]["Ann"] for e in ip.subgame_perfect(tree)["equilibria"]}
    assert believed == {2, 4}                                     # the threat to fight keeps Ann out in one of them
    out = ip.trembling_hand(tree)
    assert [(e["plan"], e["payoffs"]) for e in out["equilibria"]] == [
        ({"Ann": {"start": "quiet"}, "Bob": {"Ann came in": "share"}}, {"Ann": 4, "Bob": 1})]


@pytest.mark.parametrize("zero", [True, False])
@pytest.mark.parametrize("seed", range(20))
def test_nobody_regrets_anything_anywhere(zero, seed):
    spec, every = small(1100 + seed, 2, 4, True, ints=seed % 2 > 0)
    if zero:
        spec["root"] = zero_sum(spec["root"], 2.0)
    slip = (0.05, 0.01, 0.001)[seed % 3]
    out = ip.trembling_hand(ip.load_tree(spec), slip)
    assert out["equilibria"]
    for eq in out["equilibria"]:
        meant = {q: a if isinstance(a, dict) else {a: 1.0} for q, a in flat(eq).items()}
        assert set(meant) == set(every)                           # a plan for every situation
        real = {q: {a: slip + (1 - len(acts) * slip) * meant[q].get(a, 0.0) for a in acts} for q, (_, acts) in every.items()}
        assert list(eq["payoffs"].values()) == pytest.approx(value(spec["root"], meant))
        worst = 0.0
        for q, (who, acts) in every.items():
            i = spec["players"].index(who)
            worth = {a: value(spec["root"], {**real, q: a})[i] for a in acts}
            loss = max(worth.values()) - sum(p * worth[a] for a, p in meant[q].items())
            worst = max(worst, loss / reach(spec["root"], real, q))
        assert worst < 1e-6 and eq["worst_regret"] < 1e-6


def test_poker_without_careless_corners():
    exact = ip.solve_zero_sum(lib.kuhn_tree())
    gaps = []
    for slip in (0.05, 0.01, 0.001):
        eq, = ip.trembling_hand(lib.kuhn_tree(), slip)["equilibria"]
        assert eq["plan"]["Ann"]["K after check bet"] == "call" and eq["plan"]["Ann"]["J after check bet"] == "fold"
        gaps.append(eq["gap"])
    assert gaps[0] > gaps[2] and gaps[2] < 0.01
    assert eq["payoffs"]["Ann"] == pytest.approx(exact["value"]["Ann"], abs=0.01)
    assert len(eq["plan"]["Ann"]) == 6 >= len(exact["plan"]["Ann"])


def test_leduc():
    eq, = ip.trembling_hand(lib.leduc_tree(), 0.01)["equilibria"]
    assert eq["worst_regret"] < 1e-8 and sum(map(len, eq["plan"].values())) == 288


def test_lemke_takes_over_when_the_linear_program_is_too_coarse(monkeypatch):
    def coarse(part):
        raise RuntimeError("not accurate enough")
    want = ip.trembling_hand(lib.kuhn_tree(), 0.01)["equilibria"][0]["payoffs"]
    monkeypatch.setattr("interplay.mistakes._optimal", coarse)
    for eq in ip.trembling_hand(lib.kuhn_tree(), 0.01)["equilibria"]:
        assert eq["worst_regret"] < 1e-6 and eq["payoffs"] == pytest.approx(want, abs=0.01)


def test_doubtful_plans_are_not_returned(monkeypatch):
    monkeypatch.setattr("interplay.sequence._pivot", lambda *a: None)
    with pytest.raises(ValueError, match="no reliable plan for slip = 0.001; a larger slip may work"):
        ip.trembling_hand(lib.kuhn_tree(house=0.05))


def test_bad_input_and_traits():
    for slip in (0, -0.1, 0.5, "a", None, True, float("nan")):
        with pytest.raises(ValueError, match="slip must be"):
            ip.trembling_hand(lib.kuhn_tree(), slip)
    with pytest.raises(ValueError, match="exactly 2 players"):
        ip.trembling_hand(ip.load_tree({"players": ["A"], "root": {"payoffs": [1]}}))
    eq, = ip.trembling_hand(lib.ultimatum_tree().with_traits(envy=0.5))["equilibria"]
    assert eq["plan"]["Responder"]["after Greedy"] == "Refuse" and "adjusted_payoffs" in eq
    only = ip.trembling_hand(ip.load_tree({"players": ["A", "B"], "root": {"payoffs": [1, 2]}}))
    assert only["equilibria"][0]["payoffs"] == {"A": 1, "B": 2}


def test_interfaces(tmp_path, capsys):
    from interplay.__main__ import main
    path = tmp_path / "t.json"
    path.write_text(json.dumps(hidden_threat().to_spec()))
    main(["tree", str(path), "--slip", "0.01"])
    assert json.loads(capsys.readouterr().out)["equilibria"][0]["plan"]["Bob"] == {"Ann came in": "share"}
    m = pytest.importorskip("interplay.mcp_server")
    assert m.trembling_hand(hidden_threat().to_spec())["equilibria"][0]["payoffs"] == {"Ann": 4, "Bob": 1}
    with pytest.raises(m.ToolError, match="the limit is 600"):
        m.trembling_hand(lib.leduc_tree(house=0.05).to_spec())
