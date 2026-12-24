import itertools
import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.__main__ import main
from interplay.game import Game
from interplay.repeated import STRATEGIES, Machine, _Automaton, _setup, machine

C, D = "Cooperate", "Defect"
PD = lib.prisoners_dilemma()                    # payoffs 5, 3, 1, 0


# ------------------------------------------------------------ critical discount
def test_prisoners_dilemma_critical_discount():
    out = {tuple(e["profile"]): e for e in ip.critical_discount(PD)}
    assert out[D, D]["sufficient"] == 0
    assert out[C, C]["sufficient"] == pytest.approx(1 / 2) and out[C, C]["necessary"] == pytest.approx(1 / 2)
    assert out[C, C]["by_player"]["Row"]["temptation"] == 2
    assert out[C, D]["necessary"] is None        # the cooperator gets 0, below the security level 1


def test_other_games():
    e, = ip.critical_discount(lib.three_player_public_goods(), ["Give"] * 3)
    assert e["sufficient"] == pytest.approx(1 / 3)
    e, = ip.critical_discount(lib.chicken(), ["Swerve", "Swerve"])
    assert e["sufficient"] == pytest.approx(1 / 5)      # 7 today against 6 or 2 forever
    assert all(e["sufficient"] is None for e in ip.critical_discount(lib.matching_pennies()))


def test_sufficient_is_exactly_when_grim_trigger_works():
    checked = 0
    for seed in range(120):
        g = Game.random((2, 2 + seed % 2), seed=seed, integer=False)
        ne = ip.pure_nash(g)
        if len(ne) != 1 or len(ip.support_enumeration(g)) != 1:
            continue
        for e in ip.critical_discount(g):
            s, now = e["sufficient"], np.array(list(e["payoffs"].values()))
            assert (s is None) or e["necessary"] <= s + 1e-9
            if np.any(now < g.U[ne[0]] - 1e-9) and s is not None:
                continue                    # somebody prefers the punishment and would provoke it
            for d in np.linspace(0.02, 0.98, 13):
                r = ip.repeated_strategies(g, "grim_trigger", e["profile"], float(d))
                assert r["subgame_perfect"] == r["nash"] == (s is not None and d > s)
            checked += s is not None and 0 < s < 1
    assert checked >= 5


# -------------------------------------------------------------- folk theorem
def test_folk_theorem():
    ok = ip.folk_theorem(PD, [3, 3])
    assert ok["sustainable"] and ok["above_nash"] and ok["distribution"] == pytest.approx({f"{C} , {C}": 1})
    assert ip.folk_theorem(PD, [2.5, 2.5])["sustainable"]
    assert ip.folk_theorem(PD, [4, 4])["feasible"] is False
    low = ip.folk_theorem(PD, [0.5, 4])
    assert low["sustainable"] is False and not low["above_security"]
    # below every Nash equilibrium but above security: only the 2-player minmax theorem applies
    g = Game.from_bimatrix([[5, 0, 0], [0, 1, -9], [0, -9, -9]], [[5, 0, 0], [0, 1, -9], [0, -9, -9]])
    edge = ip.folk_theorem(g, [0.6, 0.6])
    assert edge["above_security"] and edge["sustainable"]
    three = lib.three_player_public_goods()
    assert ip.folk_theorem(three, [1.8] * 3)["sustainable"] is True
    assert ip.folk_theorem(three, [1.0] * 3)["sustainable"] is None


# ------------------------------------------------------------ named strategies
def test_strategy_thresholds():
    def sweep(name, **kw):
        return ip.patience_sweep(PD, name, [C, C], **kw)
    grim = sweep("grim_trigger")
    assert grim["thresholds"] == pytest.approx([1 / 2])
    assert grim["segments"][-1]["nash"] and grim["segments"][-1]["subgame_perfect"]
    # tit-for-tat resists alternating exploitation from (T - R) / (R - S), but its threat is not credible
    tft = sweep("tit_for_tat")
    assert tft["thresholds"] == pytest.approx([2 / 3])
    assert tft["segments"][-1]["nash"] and not any(s["subgame_perfect"] for s in tft["segments"])
    # punishing for k rounds needs delta + ... + delta^k >= 1
    assert sweep("grim_trigger", punish_rounds=2)["thresholds"] == pytest.approx([(5 ** 0.5 - 1) / 2])
    assert sweep("grim_trigger", punish_rounds=1)["thresholds"] == []
    assert not sweep("grim_trigger", punish_rounds=1)["segments"][0]["nash"]
    assert sweep("always_punishment")["segments"] == [{"from": 0, "to": 0.99, "nash": True, "subgame_perfect": True}]
    assert not sweep("always_target")["segments"][0]["nash"]


def test_win_stay_lose_shift():
    # one round of (1,1) punishes; with a reward of 4 that suffices from delta = 1/3
    g = Game.from_bimatrix([[4, 0], [5, 1]], [[4, 5], [0, 1]], strategies=[[C, D]] * 2)
    out = ip.patience_sweep(g, "win_stay_lose_shift", [C, C])
    assert out["thresholds"] == pytest.approx([1 / 3])
    assert out["segments"][-1]["subgame_perfect"]


def test_paths_payoffs_and_weak_point():
    r = ip.repeated_strategies(PD, ["tit_for_tat", "always_punishment"], [C, C], 0.8)
    assert r["path"] == {"start": [[C, D]], "cycle": [[D, D]]}
    assert r["payoffs"] == pytest.approx({"Row": 0.8, "Col": 0.2 * 5 + 0.8})
    r = ip.repeated_strategies(PD, "tit_for_tat", [C, C], 0.8)
    assert r["nash"] and not r["subgame_perfect"] and r["payoffs"] == pytest.approx({"Row": 3, "Col": 3})
    assert r["weak_point"]["gain"] > 0 and D in r["weak_point"]["when_play_should_be"]
    r = ip.repeated_strategies(PD, "grim_trigger", [C, C], 0.3)
    assert not r["nash"] and r["deviation_gain"]["Row"] == pytest.approx(0.7 * 5 + 0.3 - 3)


def test_custom_machine():
    # start by defecting once, then behave like grim trigger
    late = Machine([1, 0, 1], [[1, 1, 1, 1], [1, 2, 2, 2], [2, 2, 2, 2]])
    r = ip.repeated_strategies(PD, late, [C, C], 0.9)
    assert r["path"] == {"start": [[D, D]], "cycle": [[C, C]]} and r["subgame_perfect"]
    assert r["payoffs"]["Row"] == pytest.approx(0.1 * 1 + 0.9 * 3)


@pytest.mark.parametrize("pair", list(itertools.product(STRATEGIES, repeat=2)))
def test_against_brute_force(pair):
    """Values by simulation; best replies by trying every deviation plan over a horizon."""
    delta, T = 0.6, 9
    A, *_ = _setup(PD, list(pair), [C, C], None, 2)
    r = A.check(delta)
    q, total = 0, np.zeros(2)
    for t in range(80):
        total += (1 - delta) * delta ** t * A.U[q]
        q = A.next[q]
    assert total == pytest.approx(r["V"][0], abs=1e-9)
    for i in range(2):
        best = -np.inf
        for plan in itertools.product(range(2), repeat=T):
            q, v = 0, 0.0
            for t, a in enumerate(plan):
                v += (1 - delta) * delta ** t * A.dev_U[i][q, a]
                q = A.dev_next[i][q, a]
            best = max(best, v)
        gain = best - r["V"][0, i]                      # exact up to what happens after round T
        assert gain <= r["nash"][i] + 1e-9 - min(0, PD.U.min()) * delta ** T
        assert r["nash"][i] <= gain + PD.U.max() * delta ** T + 1e-9


@pytest.mark.parametrize("seed", range(12))
def test_random_machines_perfect_implies_nash(seed):
    rng = np.random.default_rng(seed)
    g = Game.random((2, 3), seed=seed, integer=False)
    ms = [Machine(rng.integers(0, m, 3), rng.integers(0, 3, (3, 6))) for m in g.shape]
    A = _Automaton(g, ms)
    for d in (0, 0.3, 0.7, 0.95):
        r = A.check(d)
        assert r["nash"].max() <= 1e-8 or r["perfect"] > 1e-9
        assert np.all(r["nash"] >= 0)


def test_composes_with_traits():
    # caring about the other (theta = 0.2) lowers the patience needed to cooperate
    kind = ip.with_traits(PD, 0.2)
    assert ip.pure_nash(kind) == [(1, 1)]
    e, = ip.critical_discount(kind, [C, C])
    assert e["sufficient"] == pytest.approx((5 - 3.6) / (5 - 1.2)) and e["sufficient"] < 0.5


# ------------------------------------------------------------------- learning
def test_learn_strategy_by_hand():
    two = ["tit_for_tat", "always_target"]
    # after Row defects, tit-for-tat answers D (0.9) and the unconditional cooperator slips (0.1)
    r = ip.learn_strategy(PD, "Col", [[D, C], [C, D]], [C, C], two, noise=0.1)
    assert r["trace"][0] == pytest.approx({"tit_for_tat": 0.5, "always_target": 0.5})
    assert r["beliefs"] == pytest.approx({"tit_for_tat": 0.9, "always_target": 0.1})
    assert r["next_move"] == pytest.approx({C: 0.9, D: 0.1})        # Row went back to C: both cooperate
    r = ip.learn_strategy(PD, 1, [[D, C]], [C, C], two, prior=[0.8, 0.2], noise=0)
    assert r["next_move"] == pytest.approx({C: 0.2, D: 0.8})
    with pytest.raises(ValueError, match="no candidate explains round 1"):
        ip.learn_strategy(PD, 1, [[C, D]], [C, C], two, noise=0)
    assert ip.learn_strategy(PD, 0, [], [C, C])["beliefs"] == pytest.approx(dict.fromkeys(STRATEGIES, 0.2))


@pytest.mark.parametrize("truth", STRATEGIES)
def test_learning_finds_the_true_strategy(truth):
    rng = np.random.default_rng(0)
    m, q, history = machine(PD, 1, truth, (0, 0), (1, 1)), 0, []
    for _ in range(60):
        a = m.play[q] if rng.random() > 0.05 else 1 - m.play[q]
        history.append([int(rng.integers(2)), int(a)])
        q = m.step[q, 2 * history[-1][0] + history[-1][1]]
    beliefs = ip.learn_strategy(PD, "Col", history, [C, C])["beliefs"]
    # once grim trigger is set off it looks exactly like always defecting from then on
    same = {"grim_trigger", "always_punishment"}
    top = max(beliefs, key=beliefs.get)
    assert top == truth or {top, truth} <= same


def test_bayesq_agrees():
    bayesq = pytest.importorskip("bayesq")
    history = [[C, C], [D, C], [C, D], [C, C], [D, C], [D, D]]
    kw = dict(prior=[0.3, 0.3, 0.2, 0.1, 0.1], noise=0.08)
    spec, evidence = ip.strategy_network(PD, "Col", history, [C, C], **kw)
    net = bayesq.BayesNet(spec)
    want = ip.learn_strategy(PD, "Col", history, [C, C], **kw)
    assert net.predict_proba("Strategy", evidence).to_dict() == pytest.approx(want["beliefs"])
    seen = {k: evidence[k] for k in list(evidence)[:3]}
    assert net.predict_proba("Strategy", seen).to_dict() == pytest.approx(want["trace"][2])
    assert net.explain("Strategy=tit_for_tat", evidence) is not None


@pytest.mark.parametrize("kw, msg", [
    (dict(noise=1), "noise"), (dict(candidates=[]), "candidates"), (dict(candidates=["nice"]), "unknown strategy"),
    (dict(prior=[1]), "prior"), (dict(history=[[C]]), r"history\[0\]"), (dict(player="Zed"), "unknown player")])
def test_bad_learning_arguments(kw, msg):
    with pytest.raises(ValueError, match=msg):
        ip.learn_strategy(PD, **{"player": 1, "history": [[C, C]], "target": [C, C], **kw})


# -------------------------------------------------------------------- errors
@pytest.mark.parametrize("kw, msg", [
    (dict(delta=1), "delta"), (dict(delta=-0.1), "delta"), (dict(delta="x"), "delta"),
    (dict(strategies="nice"), "unknown strategy"), (dict(strategies=["grim_trigger"]), "one per player"),
    (dict(target=[C]), "one strategy per player"), (dict(target=[C, "Fly"]), "strategy of Col"),
    (dict(punish_rounds=0), "punish_rounds"), (dict(punish_rounds=10 ** 6), "punish_rounds"),
    (dict(strategies=Machine([0], [[0]])), "shape"), (dict(strategies=Machine([7], [[0] * 4])), "out of range")])
def test_bad_arguments(kw, msg):
    with pytest.raises(ValueError, match=msg):
        ip.repeated_strategies(PD, **{"strategies": "grim_trigger", "target": [C, C], "delta": 0.5, **kw})


def test_more_errors():
    with pytest.raises(ValueError, match="2 pure Nash"):
        ip.repeated_strategies(lib.chicken(), "grim_trigger", ["Swerve"] * 2, 0.5)
    with pytest.raises(ValueError, match="low < high"):
        ip.patience_sweep(PD, "grim_trigger", [C, C], high=1)
    with pytest.raises(ValueError, match="finite"):
        ip.folk_theorem(PD, [1])


def test_cli(tmp_path, capsys):
    f = tmp_path / "g.json"
    f.write_text(json.dumps(ip.game_to_spec(PD)))
    def run(*a):
        main(["repeat", str(f), *a])
        return json.loads(capsys.readouterr().out)
    assert len(run()) == 4
    assert run("--target", C, C)[0]["sufficient"] == pytest.approx(0.5)
    assert run("--target", C, C, "--strategies", "tit_for_tat")["thresholds"] == pytest.approx([2 / 3])
    assert run("--target", C, C, "--strategies", "tit_for_tat", "grim_trigger", "--delta", "0.9")["nash"]
    for bad in (["--strategies", "tit_for_tat"], ["--delta", "0.5"], ["--target", C]):
        with pytest.raises(SystemExit):
            main(["repeat", str(f), *bad])
