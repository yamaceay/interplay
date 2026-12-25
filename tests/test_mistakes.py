"""The trembling hand, checked situation by situation on the nested description."""
import itertools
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


# --- own_slips=False: quasi-perfect equilibrium ---------------------------------------------

def safe_or_risky(good):
    """Risky needs a second move by the same player, who may spoil it."""
    return ip.load_tree({"players": ["Ann", "Bob"], "root": {"player": "Ann", "actions": {
        "safe": {"payoffs": [1, 0]},
        "risky": {"player": "Ann", "info": "later", "actions": {"good": {"payoffs": [good, 0]}, "bad": {"payoffs": [0, 0]}}}}}})


def test_fear_of_your_own_mistakes():
    def start(own_slips):
        eq, = ip.trembling_hand(safe_or_risky(1.005), 0.01, own_slips)["equilibria"]
        return eq["plan"]["Ann"]["start"]
    assert start(True) == "safe" and start(False) == "risky"       # 0.99 * 1.005 < 1 < 1.005


def test_indifferent_if_you_trust_yourself():
    from interplay.mistakes import _Slippery, _Trusting
    tree = safe_or_risky(1)
    names = [x.name for x in tree.infos]
    for p in (0.0, 0.3, 1.0):                                     # how often risky is meant
        plan = {q: np.array([1 - p, p] if name == "start" else [1.0, 0.0]) for q, name in enumerate(names)}
        assert _Trusting(tree, 0.01).judge(plan)[2] == pytest.approx(0, abs=1e-12)
        assert _Slippery(tree, 0.01).judge(plan)[2] == pytest.approx(0.01 * p)
    eq, = ip.trembling_hand(tree, 0.01)["equilibria"]
    assert eq["plan"]["Ann"]["start"] == "safe"


def own_moves(x, players, path=(), mine=None, out=None):
    """{situation: that player's own earlier [(situation, action)]}"""
    mine, out = mine or {}, {} if out is None else out
    if "payoffs" in x:
        return out
    if "player" in x:
        who, q = x["player"], label(x, path)
        out[q] = mine.get(who, [])
    for a, y in below(x):
        own_moves(y, players, (*path, a), {**mine, who: [*out[q], (q, a)]} if "player" in x else mine, out)
    return out


@pytest.mark.parametrize("zero", [True, False])
@pytest.mark.parametrize("seed", range(20))
def test_nobody_regrets_anything_who_trusts_their_own_later_moves(zero, seed):
    spec, every = small(1300 + seed, 2, 4, True, ints=seed % 2 > 0)
    if zero:
        spec["root"] = zero_sum(spec["root"], 2.0)
    slip = (0.05, 0.02, 0.01)[seed % 3]
    before = own_moves(spec["root"], spec["players"])
    out = ip.trembling_hand(ip.load_tree(spec), slip, own_slips=False)
    assert out["equilibria"] and out["own_slips"] is False
    for eq in out["equilibria"]:
        meant = {q: a if isinstance(a, dict) else {a: 1.0} for q, a in flat(eq).items()}
        assert set(meant) == set(every)
        real, weight = {}, {}
        for q in sorted(every, key=lambda q: len(before[q])):
            acts, w = every[q][1], weight[before[q][-1]] if before[q] else 1.0
            low = slip ** (len(before[q]) + 1)
            for a in acts:
                weight[q, a] = low + meant[q].get(a, 0.0) * (w - len(acts) * low)
            real[q] = {a: weight[q, a] / w for a in acts}
            assert sum(real[q].values()) == pytest.approx(1) and min(real[q].values()) > 0
        worst = 0.0
        for q, (who, acts) in every.items():
            i, worth = spec["players"].index(who), {}
            for a in acts:                                        # then go on as well as possible
                later = [r for r in every if (q, a) in before[r]]
                worth[a] = max(value(spec["root"], {**real, q: a, **dict(zip(later, pick))})[i]
                               for pick in itertools.product(*(every[r][1] for r in later)))
            loss = max(worth.values()) - sum(p * worth[a] for a, p in meant[q].items())
            worst = max(worst, loss / reach(spec["root"], real, q))
        assert worst < 1e-6 and eq["worst_regret"] < 1e-6


def test_poker_when_players_trust_themselves():
    for slip in (0.01, 0.001):
        eq, = ip.trembling_hand(lib.kuhn_tree(), slip, own_slips=False)["equilibria"]
        assert eq["payoffs"]["Ann"] == pytest.approx(-1 / 18, abs=slip / 100) and eq["worst_regret"] < 1e-9
    gaps = []
    for slip in (0.02, 0.005, 0.002):                             # the last one needs refinement
        eq, = ip.trembling_hand(lib.leduc_tree(), slip, own_slips=False)["equilibria"]
        assert eq["worst_regret"] < 1e-8 and eq["payoffs"]["Ann"] == pytest.approx(-0.0856064, abs=1e-3)
        gaps.append(eq["gap"])
    assert gaps[0] > 0.05 and gaps[2] < 0.01
    with pytest.raises(ValueError, match="a larger slip may work"):
        ip.trembling_hand(lib.leduc_tree(), 1e-6, own_slips=False)


@pytest.mark.parametrize("own_slips", [True, False])
def test_warns_if_the_slip_is_too_large(own_slips):
    def notes(tree, slip):
        return ip.trembling_hand(tree, slip, own_slips).get("notes", [])
    assert "slip = 0.02 is large for this tree" in notes(lib.leduc_tree(), 0.02)[0]
    if not own_slips:                                             # small against the range, not against the usual pots
        assert "0.07% of the payoff range and 0.5% of the typical swing" in notes(lib.leduc_tree(), 0.005)[0]
        assert not notes(lib.leduc_tree(), 0.002)
    assert notes(lib.kuhn_tree(), 0.05) and not notes(lib.kuhn_tree(), 0.001)
    assert not notes(ip.load_tree({"players": ["A", "B"], "root": {"payoffs": [1, 2]}}), 0.1)


def test_scales_of_the_warning():
    from interplay.mistakes import _Slippery
    tree = safe_or_risky(1.005)
    out = ip.trembling_hand(tree, 0.01)                           # always 1, so the range is the only scale
    assert out["equilibria"][0]["gap_share"] == pytest.approx(0.005 / 1.005)
    assert "0.50% of the payoff range. A smaller" in out["notes"][0]
    coin = ip.load_tree({"players": ["A", "B"], "root": {"chance": {
        "x": {"prob": 0.25, "then": {"payoffs": [4, 0]}}, "y": {"prob": 0.75, "then": {"payoffs": [0, 1]}}}}})
    assert _Slippery(coin, 0.01).swing({}) == pytest.approx(4 * (0.25 * 0.75) ** 0.5)
    same = ip.trembling_hand(ip.load_tree({"players": ["A", "B"], "root": {"payoffs": [1, 2]}}))
    assert same["equilibria"][0]["gap_share"] == 0 and "notes" not in same


@pytest.mark.parametrize("seed", range(10))
def test_both_linear_programs_agree(seed):
    from interplay.mistakes import _Trusting
    from interplay.sequence import _optimal
    spec, _ = small(1500 + seed, 2, 4, True)
    spec["root"] = zero_sum(spec["root"], 2.0)
    part = _Trusting(ip.load_tree(spec), 0.03)
    assert part.optimal()[0] == pytest.approx(_optimal(part)[0], abs=1e-7)


def test_hidden_threat_and_interfaces_without_own_slips(tmp_path, capsys):
    from interplay.__main__ import main
    eq, = ip.trembling_hand(hidden_threat(), own_slips=False)["equilibria"]
    assert eq["plan"] == {"Ann": {"start": "quiet"}, "Bob": {"Ann came in": "share"}}
    with pytest.raises(ValueError, match="own_slips must be True or False"):
        ip.trembling_hand(hidden_threat(), own_slips="no")
    path = tmp_path / "t.json"
    path.write_text(json.dumps(safe_or_risky(1.005).to_spec()))
    main(["tree", str(path), "--slip", "0.01", "--trust-own-moves"])
    assert json.loads(capsys.readouterr().out)["equilibria"][0]["plan"]["Ann"]["start"] == "risky"
    with pytest.raises(SystemExit):
        main(["tree", str(path), "--trust-own-moves"])
    assert "needs --slip" in capsys.readouterr().err
    m = pytest.importorskip("interplay.mcp_server")
    assert m.trembling_hand(safe_or_risky(1.005).to_spec(), 0.01, own_slips=False)["equilibria"][0]["plan"]["Ann"]["start"] == "risky"
