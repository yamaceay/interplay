import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.__main__ import main
from interplay.game import Game
from interplay.repeated import STRATEGIES

C, D = "Cooperate", "Defect"
PD = lib.prisoners_dilemma()                    # payoffs 5, 3, 1, 0
PAIR = ["tit_for_tat", "always_target"]


def reply(delta, candidates=PAIR, prior=None, history=(), game=PD, **kw):
    return ip.best_reply(game, 1, list(history), [0, 0], delta, candidates, prior, **kw)


# ---------------------------------------------------------- hand-computed answers
def test_known_opponents():
    r = reply(0.8, ["tit_for_tat"])
    assert r["best_move"] == C and r["value"] == pytest.approx(3) == r["if_known"] == r["without_watching"]
    assert r["plan"]["tit_for_tat"] == {"start": [], "cycle": [[C, C]], "value": pytest.approx(3)}
    r = reply(0.6, ["tit_for_tat"])                 # below 2/3: take turns, 5 / (1 + delta)
    assert r["value"] == pytest.approx(5 / 1.6) and r["plan"]["tit_for_tat"]["cycle"] == [[D, C], [C, D]]
    assert reply(0.9, ["always_target"])["value"] == pytest.approx(5)
    assert reply(0.9, ["always_punishment"])["best_move"] == D
    assert reply(0.9, ["grim_trigger"])["best_move"] == C
    assert reply(0.4, ["grim_trigger"])["value"] == pytest.approx(0.6 * 5 + 0.4)


def test_a_test_worth_making():
    # 90% tit-for-tat. Defect once, make peace, and from round 3 on you know who it is:
    # 0.1*5 + 0.09*(0.1*3) + 0.81*(0.9*3 + 0.1*5) = 3.119, against 3 for always cooperating
    r = reply(0.9, prior=[0.9, 0.1])
    assert r["best_move"] == D and r["is_test"]
    assert r["value"] == pytest.approx(3.119) and r["moves"][C]["value"] < r["value"]
    assert r["without_watching"] == pytest.approx(3) and r["if_known"] == pytest.approx(0.9 * 3 + 0.1 * 5)
    assert r["moves"][D]["this_round"] == 5 and r["moves"][C]["this_round"] == 3
    assert r["plan"]["tit_for_tat"]["start"] == [[D, C], [C, D]] and r["plan"]["tit_for_tat"]["cycle"] == [[C, C]]
    assert r["plan"]["always_target"]["cycle"] == [[D, C]]


def test_do_not_test_a_grudge():
    # the same doubt about grim trigger: one defection would cost cooperation forever
    r = reply(0.9, ["grim_trigger", "always_target"], [0.9, 0.1])
    assert r["best_move"] == C and not r["is_test"] and r["value"] == pytest.approx(3)
    assert reply(0.9, ["grim_trigger", "always_target"], [0.01, 0.99])["best_move"] == D


def test_history_matters():
    kind = [[D, C], [D, C], [D, C]]                 # never retaliated
    r = reply(0.9, history=kind)
    assert r["beliefs"]["always_target"] > 0.99 and r["best_move"] == D
    r = reply(0.9, history=[[D, C], [C, D]])        # retaliated once
    assert r["beliefs"]["tit_for_tat"] > 0.9
    certain = reply(0.9, history=[[D, C], [C, D]], noise=0)
    assert certain["beliefs"]["always_target"] == 0 and set(certain["plan"]) == {"tit_for_tat"}
    assert certain["best_move"] == C


# ----------------------------------------------------------------- brute force
def rule(name, mine, theirs, target, punish):
    """Independent re-statement of the strategies: next action given both histories."""
    good = [(a, b) == target for a, b in zip(mine, theirs)]
    if name == "always_target":
        return target[1]
    if name == "always_punishment":
        return punish[1]
    if name == "grim_trigger":
        return target[1] if all(good) else punish[1]
    if name == "tit_for_tat":
        return target[1] if not mine or mine[-1] == target[0] else punish[1]
    last_ok = not mine or good[-1] or (mine[-1], theirs[-1]) == punish
    return target[1] if last_ok else punish[1]


def expectimax(U, w, delta, depth, target, punish, watch=True, mine=(), theirs=None):
    """Optimal value over ``depth`` rounds by searching every plan. theirs[name] = their past."""
    if depth == 0:
        return 0.0
    theirs = theirs or {c: () for c in w}
    moves = {c: rule(c, mine, theirs[c], target, punish) for c in w}
    best = -np.inf
    for a in range(U.shape[0]):
        v = (1 - delta) * sum(w[c] * U[a, moves[c]] for c in w)
        for b in sorted(set(moves.values())) if watch else [None]:
            part = {c: w[c] for c in w if b is None or moves[c] == b}
            v += delta * expectimax(U, part, delta, depth - 1, target, punish, watch, (*mine, a),
                                    {c: (*theirs[c], moves[c]) for c in part})
        best = max(best, v)
    return best


@pytest.mark.parametrize("seed", range(10))
def test_matches_exhaustive_search(seed):
    rng = np.random.default_rng(seed)
    g = PD if seed == 0 else Game(rng.uniform(0, 5, (2, 2, 2)))
    w = rng.dirichlet(np.ones(len(STRATEGIES)))
    delta, depth = 0.4, 9
    r = ip.best_reply(g, 1, [], [0, 0], delta, prior=w, punishment=[1, 1])
    U, odds = g.U[..., 0], dict(zip(STRATEGIES, w))
    slack = delta ** depth * 5                       # payoffs are in [0, 5]: the ignored tail
    for watch, key in ((True, "value"), (False, "without_watching")):
        v = expectimax(U, odds, delta, depth, (0, 0), (1, 1), watch)
        assert v - 1e-9 <= r[key] <= v + slack + 1e-9
    known = sum(odds[c] * expectimax(U, {c: 1.0}, delta, depth, (0, 0), (1, 1)) for c in STRATEGIES)
    assert known - 1e-9 <= r["if_known"] <= known + slack + 1e-9


@pytest.mark.parametrize("seed", range(12))
def test_internal_consistency(seed):
    rng = np.random.default_rng(100 + seed)
    g = Game.random((3, 2) if seed % 2 else (2, 4), seed=seed, integer=False)
    them, history = seed % 2, [[int(rng.integers(m)) for m in g.shape] for _ in range(seed % 5)]
    r = ip.best_reply(g, them, history, [0, 0], float(rng.uniform(0, 0.95)), punishment=[1, 1], noise=0.1)
    assert r["without_watching"] - 1e-8 <= r["value"] <= r["if_known"] + 1e-8
    assert r["moves"][r["best_move"]]["value"] == pytest.approx(r["value"])
    # following the plan against each candidate really earns the promised value on average
    assert sum(r["beliefs"][c] * p["value"] for c, p in r["plan"].items()) == pytest.approx(r["value"])
    first = {(p["start"] + p["cycle"])[0][1 - them] for p in r["plan"].values()}
    assert first == {r["best_move"]}


def test_player_order_does_not_matter():
    a = reply(0.9, prior=[0.9, 0.1])
    b = ip.best_reply(PD, "Row", [], [C, C], 0.9, PAIR, [0.9, 0.1])     # symmetric game
    assert b["player"] == "Col" and a["value"] == pytest.approx(b["value"]) and a["best_move"] == b["best_move"]
    assert b["plan"]["tit_for_tat"]["start"] == [[C, D], [D, C]]


def test_impatient_case_agrees_with_bayesq():
    """delta = 0 is a one-shot decision, which bayesq can solve on its own."""
    bayesq = pytest.importorskip("bayesq")
    history = [[D, C], [C, D], [C, C]]
    for g in (PD, lib.stag_hunt()):
        kw = dict(candidates=STRATEGIES, punishment=[1, 1], noise=0.1)
        r = ip.best_reply(g, 1, [[int(x == D) for x in p] for p in history], [0, 0], 0, **kw)
        spec, evidence = ip.strategy_network(g, 1, [[int(x == D) for x in p] for p in history], [0, 0], **kw)
        now = {c: p["start"] + p["cycle"] for c, p in r["plan"].items()}
        mine, theirs = g.strategies
        spec["Theirs"] = {"states": theirs, "parents": ["Strategy"],
                          "cpt": {c: [float(now[c][0][1] == s) for s in theirs] for c in STRATEGIES}}
        spec["Mine"] = {"states": mine, "cpt": [0.5, 0.5]}
        cells = [f"{a}{b}" for a in range(2) for b in range(2)]
        spec["Outcome"] = {"states": cells, "parents": ["Mine", "Theirs"],
                           "cpt": {(mine[a], theirs[b]): [float(x == f"{a}{b}") for x in cells]
                                   for a in range(2) for b in range(2)}}
        worth = {"Outcome": {f"{a}{b}": float(g.U[a, b, 0]) for a in range(2) for b in range(2)}}
        d = bayesq.BayesNet(spec).decide("Mine", worth, evidence)
        assert d.best == r["best_move"]
        assert dict(d.expected) == pytest.approx({a: m["this_round"] for a, m in r["moves"].items()})
        told = dict(bayesq.BayesNet(spec).value_of_information("Mine", worth, evidence, ["Strategy"]))
        assert told["Strategy"] == pytest.approx(r["if_known"] - r["value"])


# -------------------------------------------------------------------- errors
@pytest.mark.parametrize("kw, msg", [
    (dict(delta=1), "delta"), (dict(delta="x"), "delta"), (dict(noise=1), "noise"), (dict(candidates=[]), "candidates"),
    (dict(prior=[1]), "prior"), (dict(game=lib.three_player_public_goods()), "2-player"),
    (dict(game=lib.chicken()), "punishment"), (dict(history=[[C]]), "history")])
def test_bad_arguments(kw, msg):
    with pytest.raises(ValueError, match=msg):
        reply(**{"delta": 0.5, **kw})


def test_cli(tmp_path, capsys):
    f = tmp_path / "g.json"
    f.write_text(json.dumps(ip.game_to_spec(PD)))
    args = ["reply", str(f), "--target", C, C, "--delta", "0.9"]
    main([*args, "--candidates", *PAIR, "--prior", "0.9", "0.1"])
    assert json.loads(capsys.readouterr().out)["value"] == pytest.approx(3.119)
    main([*args, "--history", json.dumps([[D, C], [C, D]])])
    beliefs = json.loads(capsys.readouterr().out)["beliefs"]        # three strategies retaliate alike
    assert beliefs["tit_for_tat"] == pytest.approx(beliefs["grim_trigger"]) == pytest.approx(19 / 59)
    for bad in (["--history", "{}"], ["--prior", "1"]):
        with pytest.raises(SystemExit):
            main([*args, *bad])
