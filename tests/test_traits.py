import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.__main__ import main
from interplay.game import Game

C, D = "Cooperate", "Defect"
RECIPROCAL = [{"player": "Row", "when": {"Col": D}, "theta": 0},
              {"player": "Col", "when": {"Row": D}, "theta": 0}]


def profiles(entries):
    return [tuple(e["profile"]) for e in entries]


# ------------------------------------------------------------ transformation
def test_theta_forms():
    g = lib.prisoners_dilemma()                     # payoffs 5, 3, 1, 0
    assert np.array_equal(ip.with_traits(g).U, g.U)
    assert ip.with_traits(g, 0.5).U[0, 1] == pytest.approx([2.5, 5])
    assert ip.with_traits(g, [0.5, 0]).U[0, 1] == pytest.approx([2.5, 5])
    assert ip.with_traits(g, [0, 0.5]).U[1, 0] == pytest.approx([5, 2.5])
    assert np.array_equal(ip.with_traits(g, [[9, 0.5], [0, 9]]).U, ip.with_traits(g, [0.5, 0]).U)


def test_extreme_traits():
    g = Game.random((3, 2, 2), seed=1)
    total = g.U.sum(-1, keepdims=True)
    assert np.allclose(ip.with_traits(g, 1).U, total)
    assert np.allclose(ip.with_traits(lib.chicken(), -1).U.sum(-1), 0)
    # full altruism: the outcome with the highest total payoff is an equilibrium
    best = np.unravel_index(total[..., 0].argmax(), g.shape)
    assert best in ip.pure_nash(ip.with_traits(g, 1))


def test_three_player_matrix_direction():
    g = Game.random((2, 2, 2), seed=2)
    T = np.zeros((3, 3)); T[0, 2] = 0.5
    V = ip.with_traits(g, T).U
    assert np.allclose(V[..., 0], g.U[..., 0] + 0.5 * g.U[..., 2])
    assert np.array_equal(V[..., 1:], g.U[..., 1:])
    assert np.allclose(ip.with_traits(g, rules=[{"player": 0, "toward": 2, "theta": 0.5}]).U, V)


def test_rules_are_local_and_later_ones_win():
    g = lib.prisoners_dilemma()
    V = ip.with_traits(g, 0.8, RECIPROCAL).U
    assert V[0, 0] == pytest.approx([5.4, 5.4]) and V[1, 1] == pytest.approx([1, 1])
    assert V[0, 1] == pytest.approx([0, 5])          # Row exploited: no concern; Col still has 0.8 * 0
    V = ip.with_traits(g, rules=[{"player": 0, "theta": 1}, {"player": 0, "when": {0: 0}, "theta": -1}]).U
    assert V[..., 0] == pytest.approx(np.array([[0, -5], [5, 2]]))


@pytest.mark.parametrize("seed", range(5))
def test_intervals_contain_every_realization(seed):
    rng = np.random.default_rng(seed)
    lo = rng.uniform(-5, 5, (2, 3, 2)); hi = lo + rng.uniform(0, 2, lo.shape)
    g = Game((lo + hi) / 2, U_low=lo, U_high=hi)
    T = rng.uniform(-1, 1, (2, 2))
    a = ip.with_traits(g, T)
    for _ in range(50):
        V = ip.with_traits(Game(rng.uniform(lo, hi)), T).U
        assert np.all(a.U_low <= V + 1e-12) and np.all(V <= a.U_high + 1e-12)
    assert np.allclose((a.U_low + a.U_high) / 2, a.U)


# ---------------------------------------------------------------- equilibria
def test_reciprocity_turns_the_dilemma_into_a_stag_hunt():
    g = lib.prisoners_dilemma()
    assert profiles(ip.trait_equilibria(g)["pure_nash"]) == [(D, D)]
    assert profiles(ip.trait_equilibria(g, 0.8)["pure_nash"]) == [(C, C)]
    out = ip.trait_equilibria(g, 0.8, RECIPROCAL)
    assert profiles(out["pure_nash"]) == [(C, C), (D, D)]
    assert out["pure_nash"][0]["payoffs"] == {"Row": 3, "Col": 3}
    assert out["pure_nash"][0]["adjusted_payoffs"] == pytest.approx({"Row": 5.4, "Col": 5.4})
    assert len(out["mixed_nash"]) == 1 and out["mixed_nash"][0]["nash_gap"] < 1e-8


def test_mixed_equilibria_notes():
    assert "2 players" in ip.trait_equilibria(lib.three_player_public_goods(), 0.1)["mixed_note"]
    assert "too large" in ip.trait_equilibria(lib.rock_paper_scissors(), max_support_size=3)["mixed_note"]


def test_nash_2p_lifts_back_to_full_and_restricted_games():
    g = lib.prisoners_dilemma()
    (x, y), = ip.equilibria.nash_2p(g)
    assert x.tolist() == y.tolist() == [0, 1]
    big = Game.random((5, 4), seed=3, integer=False)
    sub = big.restrict([[1, 3, 4], [0, 2, 3]])
    found = ip.equilibria.nash_2p(sub)
    assert found and all(ip.nash_gap(sub, s) < 1e-7 for s in found)
    assert len(found) == len(ip.support_enumeration(sub))


# --------------------------------------------------------------------- sweep
def test_prisoners_dilemma_thresholds():
    out = ip.trait_sweep(lib.prisoners_dilemma(), 0, 1)
    assert out["thresholds"] == pytest.approx([1 / 4, 2 / 3])
    assert [[tuple(p) for p in s["pure_nash"]] for s in out["segments"]] == [
        [(D, D)], [(C, D), (D, C)], [(C, C)]]
    assert [s["dominant"] for s in out["segments"]] == [
        {"Row": D, "Col": D}, {}, {"Row": C, "Col": C}]


def test_public_goods_threshold():
    # giving costs 1, returns 0.6 to each player: worth it once 0.6 + 2 * 0.6 * t > 1
    out = ip.trait_sweep(lib.three_player_public_goods(), 0, 1)
    assert out["thresholds"] == pytest.approx([1 / 3])
    assert out["segments"][1]["pure_nash"] == [["Give"] * 3]


def test_vary_toward_and_rules():
    g = lib.prisoners_dilemma()
    one = ip.trait_sweep(g, 0, 1, vary=["Row"])
    assert one["segments"][-1]["pure_nash"] == [[C, D]]          # the lone altruist is exploited
    kind = ip.trait_sweep(g, 0, 1, theta=[0, 0.9], vary=[0])
    assert kind["segments"][-1]["pure_nash"] == [[C, C]]
    rec = ip.trait_sweep(g, 0, 1, rules=RECIPROCAL)
    assert rec["thresholds"] == pytest.approx([2 / 3])
    assert rec["segments"][1]["pure_nash"] == [[C, C], [D, D]]
    g3 = Game.random((2, 2, 2), seed=4)
    T = np.zeros((3, 3)); T[0, 1] = 0.35
    mid = [s for s in ip.trait_sweep(g3, vary=[0], toward=[1])["segments"] if s["from"] <= 0.35 <= s["to"]][0]
    assert [tuple(p) for p in mid["pure_nash"]] == profiles(ip.trait_equilibria(g3, T)["pure_nash"])


@pytest.mark.parametrize("shape", [(2, 2), (3, 4), (2, 3, 2)])
@pytest.mark.parametrize("seed", range(8))
def test_sweep_matches_brute_force(shape, seed):
    g = Game.random(shape, seed=700 + seed, integer=bool(seed % 2))
    base = np.random.default_rng(seed).uniform(-1, 1, (g.n, g.n))
    rules = [{"player": 0, "when": {1: 0}, "theta": 0.4}]
    out = ip.trait_sweep(g, -2, 2, theta=base, vary=[0, 1], rules=rules)
    segs = out["segments"]
    assert segs[0]["from"] == -2 and segs[-1]["to"] == 2
    assert all(a["to"] == b["from"] for a, b in zip(segs, segs[1:]))
    for s in segs:
        for f in (0.01, 0.5, 0.99):
            T = base.copy(); T[:2] = s["from"] + f * (s["to"] - s["from"])
            adj = ip.with_traits(g, T, rules)
            assert [tuple(p) for p in s["pure_nash"]] == [g.profile_label(p) for p in ip.pure_nash(adj)]
            dom = {}
            for i in range(g.n):
                M = adj.payoff_matrix(i)
                for a in range(len(M)):
                    if np.all(M[a] > np.delete(M, a, axis=0)):
                        dom[g.players[i]] = g.label(i, a)
            assert s["dominant"] == dom


def test_sweep_edge_cases():
    flat = ip.trait_sweep(Game(np.ones((2, 2, 2))))
    assert flat["thresholds"] == [] and len(flat["segments"][0]["pure_nash"]) == 4
    assert flat["dominant"] == []
    assert ip.trait_sweep(lib.matching_pennies(), -0.5, 0.5)["segments"][0]["pure_nash"] == []


# -------------------------------------------------------------------- errors
@pytest.mark.parametrize("theta", [[1, 2, 3], "x", float("nan"), [[1, 2]], None])
def test_bad_theta(theta):
    with pytest.raises(ValueError, match="theta"):
        ip.with_traits(lib.chicken(), theta)


@pytest.mark.parametrize("rule, msg", [
    ({"player": 0}, "needs"), ({"player": 0, "theta": 1, "if": {}}, "needs"), ("x", "needs"),
    ({"player": 5, "theta": 1}, "unknown player"), ({"player": 0, "theta": "a"}, "finite number"),
    ({"player": 0, "toward": 0, "theta": 1}, "differ"), ({"player": 0, "when": [1], "theta": 1}, "map"),
    ({"player": 0, "when": {"P2": "Fly"}, "theta": 1}, "unknown strategy of P2")])
def test_bad_rules(rule, msg):
    with pytest.raises(ValueError, match=msg):
        ip.with_traits(lib.chicken(), 0, [rule])


@pytest.mark.parametrize("kw", [dict(low=1, high=1), dict(high=float("inf")), dict(vary=[]),
                                dict(vary=[0], toward=[0]), dict(vary=["Zed"])])
def test_bad_sweep(kw):
    with pytest.raises(ValueError):
        ip.trait_sweep(lib.chicken(), **kw)


def test_cli(tmp_path, capsys):
    f = tmp_path / "g.json"
    f.write_text(json.dumps(ip.game_to_spec(lib.prisoners_dilemma())))
    main(["traits", str(f), "--sweep", "0", "1"])
    assert json.loads(capsys.readouterr().out)["thresholds"] == pytest.approx([1 / 4, 2 / 3])
    main(["traits", str(f), "--theta", "0.8", "--rules", json.dumps(RECIPROCAL)])
    assert len(json.loads(capsys.readouterr().out)["pure_nash"]) == 2
    for bad in (["--rules", "{}"], ["--rules", "nope"], ["--theta", "1", "2", "3"]):
        with pytest.raises(SystemExit):
            main(["traits", str(f), *bad])
