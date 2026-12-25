"""CFR against exact solutions, a separate best-answer checker, and games where learning is hard."""
import itertools
import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.sequence import _Part
from test_sequence import as_tree, zero_sum
from test_tree import flat, random_spec, small, value


def test_kuhn_and_leduc():
    for tree, known in ((lib.kuhn_tree(), -1 / 18), (lib.leduc_tree(), -0.0856064)):
        out = ip.cfr(tree, 3000, tol=2e-4)
        assert out["converges"] and out["gap"] <= 2e-4 and "joint" not in out
        assert out["payoffs"]["Ann"] == pytest.approx(known, abs=2e-4)


@pytest.mark.parametrize("n, seed", [(n, s) for n in (2, 3) for s in range(12)])
def test_gap_is_what_players_could_really_gain(n, seed):
    """After few rounds the plans are still bad: the gap must say exactly how bad."""
    spec, every = small(900 + seed, n, 4, True, ints=seed % 2 > 0)
    out = ip.cfr(ip.load_tree(spec), rounds=1 + seed, tol=0)
    full = {**{q: acts[-1] for q, (_, acts) in every.items()}, **flat(out)}
    now = value(spec["root"], full)
    assert list(out["payoffs"].values()) == pytest.approx(now)
    for i, who in enumerate(spec["players"]):
        mine = {q: acts for q, (p, acts) in every.items() if p == who}
        best = max(value(spec["root"], {**full, **dict(zip(mine, c))})[i] for c in itertools.product(*mine.values()))
        assert out["could_gain"][who] == pytest.approx(best - now[i], abs=1e-9)
    assert out["gap"] == pytest.approx(sum(out["could_gain"].values()))


@pytest.mark.parametrize("seed", range(10))
def test_random_zero_sum_trees_reach_the_exact_value(seed):
    spec, _ = small(950 + seed, 2, 5, True, ints=False)
    spec["root"] = zero_sum(spec["root"], 1.0)
    tree = ip.load_tree(spec)
    out = ip.cfr(tree, 5000, tol=1e-3)
    assert out["gap"] <= 1e-3
    assert out["payoffs"] == pytest.approx(ip.solve_zero_sum(tree)["value"], abs=1e-3)


def test_too_big_for_lemke():
    tree = lib.leduc_tree(house=0.05, ranks=6)
    assert _Part(tree).rows_needed > 4000
    with pytest.raises(ValueError, match="cfr finds approximate plans"):
        ip.subgame_perfect(tree)
    out = ip.cfr(tree, 1500, tol=0.005)
    assert not out["converges"] and out["gap"] <= 0.005
    assert out["payoffs"]["Ann"] + out["payoffs"]["Bob"] < 0


def test_leduc_decks():
    assert np.array_equal(lib.leduc_tree(ranks=3).U, lib.leduc_tree().U)
    for ranks in (2, 5):
        tree = lib.leduc_tree(ranks=ranks)
        assert sum(tree.nodes[0].probs) == pytest.approx(1) and len(tree.nodes[0].children) == ranks ** 2
    with pytest.raises(ValueError, match="2 to 13"):
        lib.leduc_tree(ranks=1)


def test_shapleys_game():
    """Learning runs in circles here, but the joint play still settles."""
    U = np.zeros((3, 3, 2))
    for k in range(3):
        U[k, k, 0] = U[k, (k + 1) % 3, 1] = k + 1
    out = ip.cfr(as_tree(U), 5000, tol=0)
    assert out["gap"] > 0.05 and not out["converges"]             # the separate plans don't settle, and it says so
    assert out["joint"]["gap"] < 1e-3 < ip.cfr(as_tree(U), 50, tol=0)["joint"]["gap"]


def test_joint_play_is_a_coarse_correlated_equilibrium():
    """The reported gap against the definition: average the rounds by hand."""
    from interplay.counterfactual import _Ends, _learn
    U = np.random.default_rng(4).normal(size=(3, 3, 2))
    game, rounds = _Ends(as_tree(U)), 200
    seen, real = [], game.gains

    def spy(weights, i):
        if i == 0:
            seen.append([w[1:].copy() for w in weights])
        return real(weights, i)
    game.gains = spy
    out = _learn(game, rounds, 0, in_turn=False)
    plays = [w for w in seen if True][:]                          # includes the checks of the averages; keep the rounds
    checks = set(np.unique(np.geomspace(1, rounds, 40).astype(int)))
    kept, at = [], 0
    for t in range(1, rounds + 1):
        kept.append(plays[at])
        at += 2 if t in checks else 1
    weight = np.arange(1, rounds + 1) ** 2.0
    mu = sum(w * np.outer(*x) for w, x in zip(weight, kept)) / weight.sum()
    gain = max((U[..., 0] * mu.sum(0)).sum(1).max() - (U[..., 0] * mu).sum(), 0) + \
        max((U[..., 1] * mu.sum(1)[:, None]).sum(0).max() - (U[..., 1] * mu).sum(), 0)
    assert sum(out["joint_could"]) == pytest.approx(gain, abs=1e-9)
    assert out["joint_payoffs"] == pytest.approx([(U[..., i] * mu).sum() for i in (0, 1)])


def test_three_players_who_choose_at_once():
    """Three-way matching pennies: subgame_perfect has no answer, cfr finds the 50/50 one."""
    def ask(k, past):
        if k == 3:
            a, b, c = past
            return {"payoffs": [float(a == b), float(b == c), float(c != a)]}
        return {"player": "ABC"[k], "info": "ABC"[k], "actions": {m: ask(k + 1, (*past, m)) for m in "ht"}}
    tree = ip.load_tree({"players": list("ABC"), "root": ask(0, ())})
    out = ip.subgame_perfect(tree)
    assert out["equilibria"] == [] and "cfr" in out["notes"][0]
    out = ip.cfr(tree)
    assert out["gap"] <= 1e-4 and out["payoffs"] == pytest.approx({"A": 0.5, "B": 0.5, "C": 0.5}, abs=1e-3)


def test_traits_odd_trees_and_bad_input():
    out = ip.cfr(lib.ultimatum_tree().with_traits(envy=0.5), 500)
    assert out["gap"] <= 1e-4 and out["payoffs"] == pytest.approx({"Proposer": 5, "Responder": 5}, abs=1e-2)
    assert "adjusted_payoffs" in out
    only = ip.cfr(ip.load_tree({"players": ["A", "B"], "root": {"payoffs": [1, 2]}}))
    assert only["payoffs"] == {"A": 1, "B": 2} and only["gap"] == 0
    for kw in ({"rounds": 0}, {"rounds": 1.5}, {"rounds": True}, {"tol": -1}, {"tol": "low"}, {"tol": float("nan")}):
        with pytest.raises(ValueError):
            ip.cfr(lib.kuhn_tree(), **kw)


def test_random_big_trees_do_not_break():
    for seed in range(6):
        n = 2 + seed % 3
        out = ip.cfr(ip.load_tree(random_spec(np.random.default_rng(seed), n, 7, True, seed % 2 > 0)), 300)
        assert np.isfinite(out["gap"]) and out["gap"] >= 0


def test_interfaces(capsys):
    from interplay.__main__ import main
    main(["tree", "kuhn", "--learn", "500"])
    out = json.loads(capsys.readouterr().out)
    assert out["gap"] < 0.01 and out["rounds"] <= 500
    m = pytest.importorskip("interplay.mcp_server")
    out = m.learn_tree(lib.leduc_tree(house=0.05).to_spec())      # solve_tree refuses this one
    assert out["gap"] < 1e-3 and out["converges"] is False
    with pytest.raises(m.ToolError, match="unknown built-in tree"):
        m.learn_tree("chess")
