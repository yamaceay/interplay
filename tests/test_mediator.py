"""Advice from a mediator, checked against every way to disobey, spelled out on the nested description."""
import itertools
import json

import numpy as np
import pytest
from scipy.optimize import linprog

import interplay as ip
from interplay import library as lib
from test_mistakes import own_moves
from test_tree import below, decisions, label, random_spec, value


def hiring():
    """A student knows how good they are; the professor only sees which of two meaningless signals
    they send. After von Stengel and Forges (2008)."""
    def professor(signal, hire, reject):
        return {"player": "Professor", "info": "sees " + signal, "actions": {"hire": {"payoffs": hire}, "reject": {"payoffs": reject}}}
    return ip.load_tree({"players": ["Student", "Professor"], "root": {"chance": {kind: {"prob": 0.5, "then": {
        "player": "Student", "info": kind, "actions": {s: professor(s, hire, [0, 6]) for s in ("X", "Y")}}}
        for kind, hire in (("good", [4, 10]), ("bad", [6, 0]))}}})


def some_tree(seed, n, depth, plans):
    for k in itertools.count():
        spec = random_spec(np.random.default_rng((seed, k)), n, depth, True)
        every = decisions(spec["root"])
        if len({who for who, _ in every.values()}) > 1 and np.prod([len(a) for _, a in every.values()]) <= plans:
            return spec


def disobeying(spec):
    """Every (player, situation, told, {situation: action} from there on)."""
    every, before = decisions(spec["root"]), own_moves(spec["root"], spec["players"])
    for q, (who, acts) in every.items():
        later = [q, *(r for r in every if every[r][0] == who and any(b[0] == q for b in before[r]))]
        for pick in itertools.product(*(every[r][1] for r in later)):
            for told in acts:
                yield spec["players"].index(who), q, told, dict(zip(later, pick))


def gap_by_hand(spec, mixture):
    """``mixture``: [(prob, {situation: {action: probability}})]"""
    worst = 0.0
    for i, q, told, switch in disobeying(spec):
        gain = 0.0
        for w, plan in mixture:
            if odds := plan[q].get(told, 0.0):
                gain += w * odds * (value(spec["root"], {**plan, **switch})[i] - value(spec["root"], {**plan, q: told})[i])
        worst = max(worst, gain)
    return worst


# ------------------------------------------------------------------- exact
@pytest.mark.parametrize("seed", range(24))
def test_nothing_better_exists(seed):
    """The same linear program, with one line for every single way to disobey."""
    spec = some_tree(seed, 2 + seed % 2, 3, 40)
    out = ip.mediator(ip.load_tree(spec))
    every = decisions(spec["root"])
    full = {q: {acts[0]: 1.0} for q, (_, acts) in every.items()}  # situations that the own plan rules out
    mixture = [(a["prob"], {**full, **{q: {b: 1.0} for mine in a["plan"].values() for q, b in mine.items()}}) for a in out["advice"]]
    assert sum(w for w, _ in mixture) == pytest.approx(1)
    assert gap_by_hand(spec, mixture) < 1e-7 and out["gap"] < 1e-7
    assert sum(w * value(spec["root"], p) for w, p in mixture) == pytest.approx(list(out["payoffs"].values()))
    joint = [dict(zip(every, pick)) for pick in itertools.product(*(acts for _, acts in every.values()))]
    worth = np.array([value(spec["root"], p) for p in joint])
    index = {tuple(p.values()): k for k, p in enumerate(joint)}
    lines = []
    for i, q, told, switch in disobeying(spec):
        lines.append([worth[index[tuple({**p, **switch}.values())], i] - worth[k, i] if p[q] == told else 0.0 for k, p in enumerate(joint)])
    # (a switch may change nothing if the situation is not reached, so no need to ask whether it is)
    best = linprog(-worth.sum(1), A_ub=lines, b_ub=np.zeros(len(lines)), A_eq=np.ones((1, len(joint))), b_eq=[1])
    assert sum(out["payoffs"].values()) == pytest.approx(-best.fun, abs=1e-6)
    assert sum(p["prob"] for p in out["outcomes"]) == pytest.approx(1)


def test_a_secret_code_helps_where_tables_see_nothing():
    tree = hiring()
    assert {tuple(e["payoffs"].values()) for e in ip.subgame_perfect(tree)["equilibria"]} == {(0, 6)}
    assert ip.correlated_equilibrium(tree.to_game())[1] == pytest.approx([0, 6], abs=1e-7)
    out = ip.mediator(tree)
    assert list(out["payoffs"].values()) == pytest.approx([4, 6]) and out["gap"] < 1e-9 and "weak_point" not in out
    assert sum(o["prob"] for o in out["outcomes"] if o["path"][0] == "bad" and o["path"][-1] == "hire") == pytest.approx(1 / 3)


def test_moving_at_once_is_the_ordinary_correlated_equilibrium():
    g = ip.Game([[[6, 6], [2, 7]], [[7, 2], [0, 0]]])
    tree = ip.load_tree({"players": ["A", "B"], "root": {"player": "A", "actions": {
        a: {"player": "B", "info": "?", "actions": {b: {"payoffs": g.U[i, j].tolist()} for j, b in enumerate("xy")}} for i, a in enumerate("xy")}}})
    for objective in ("welfare", "egalitarian", [1, 0], [2, 1]):
        assert list(ip.mediator(tree, objective)["payoffs"].values()) == pytest.approx(ip.correlated_equilibrium(g, "CE", objective)[1])


def test_poker_leaves_nothing_to_mediate():
    out = ip.mediator(lib.kuhn_tree())
    assert out["payoffs"]["Ann"] == pytest.approx(-1 / 18) and out["gap"] < 1e-9
    with pytest.raises(ValueError, match="learn_mediator"):
        ip.mediator(lib.leduc_tree())


# ---------------------------------------------------------------- learning
@pytest.mark.parametrize("seed", range(20))
def test_the_reported_gap_is_the_true_one(seed):
    from interplay.counterfactual import _Ends
    from interplay.mediator import _learn
    spec = some_tree(50 + seed, 2 + seed % 2, 4, 300)
    tree, seen = ip.load_tree(spec), []
    game = _Ends(tree)
    r = _learn(game, 7, 0.0, watch=seen.append)
    weights = np.arange(1, len(seen) + 1.0) ** r["power"]
    mixture = [(w, {tree.infos[q].name: dict(zip(tree.infos[q].actions, s[a:a + n]))
                    for p, s in zip(game.players, sigma) for q, a, n in zip(p.infos, p.first, p.n)}) for w, sigma in zip(weights / weights.sum(), seen)]
    assert max(0.0, *(g.max() for g in r["gains"])) == pytest.approx(gap_by_hand(spec, mixture), abs=1e-9)
    assert r["reach"] @ game.U == pytest.approx(sum(w * value(spec["root"], p) for w, p in mixture))


@pytest.mark.parametrize("seed", range(12))
def test_learning_gets_there(seed):
    spec = random_spec(np.random.default_rng(900 + seed), 2 + seed % 2, 4, True)
    tree = ip.load_tree(spec)
    few, many = (ip.learn_mediator(tree, r, tol=0)["gap"] for r in (30, 1500))
    assert many < 0.02 and many <= few + 1e-12


def test_known_games():
    out = ip.learn_mediator(lib.kuhn_tree(house=0.05), 3000)
    assert out["gap"] < 2e-3 and set(out["weak_point"]) == {"player", "at", "told", "could_gain"}
    assert out["weak_point"]["could_gain"] == out["gap"] == max(out["could_gain"].values())
    out = ip.learn_mediator(lib.leduc_tree(), 300)
    assert out["gap"] < 0.02 and out["payoffs"]["Ann"] == pytest.approx(-0.0856, abs=0.03) and "outcomes" not in out


def test_examples_are_drawn_fairly():
    tree = hiring()
    out = ip.learn_mediator(tree, 40, tol=0, draws=4000, seed=1)
    root = tree.to_spec()["root"]                                 # (names only situations that hide something)
    kinds = [value(root, {"after " + q if q in ("good", "bad") else q: a for mine in p.values() for q, a in mine.items()})
             for p in out["examples"]]
    assert np.mean(kinds, 0) == pytest.approx(list(out["payoffs"].values()), abs=0.15)
    assert ip.learn_mediator(tree, 40, draws=3, seed=5)["examples"] == ip.learn_mediator(tree, 40, draws=3, seed=5)["examples"]


def test_input_traits_and_edges():
    tree = hiring()
    for bad in ("best", [1], [1, "x"], [1, float("nan")], None):
        with pytest.raises(ValueError, match="objective must be"):
            ip.mediator(tree, bad)
    for args in (dict(rounds=0), dict(rounds=1.5), dict(draws=-1), dict(tol=-1), dict(rounds=True)):
        with pytest.raises(ValueError, match="must be"):
            ip.learn_mediator(tree, **args)
    for f in (ip.mediator, ip.learn_mediator):
        kind = f(tree.with_traits(theta=0.5))
        assert "adjusted_payoffs" in kind and kind["gap"] < 1e-3
        alone = f(ip.load_tree({"players": ["A"], "root": {"player": "A", "actions": {"a": {"payoffs": [1]}, "b": {"payoffs": [2]}}}}))
        assert alone["payoffs"]["A"] == pytest.approx(2, abs=1e-3)
        end = f(ip.load_tree({"players": ["A", "B"], "root": {"payoffs": [1, 2]}}))
        assert end["payoffs"] == {"A": 1, "B": 2} and end["gap"] == 0


def test_interfaces(tmp_path, capsys):
    from interplay.__main__ import main
    path = tmp_path / "t.json"
    path.write_text(json.dumps(hiring().to_spec()))
    main(["tree", str(path), "--mediator"])
    assert sum(json.loads(capsys.readouterr().out)["payoffs"].values()) == pytest.approx(10, abs=1e-3)
    main(["tree", str(path), "--mediator", "egalitarian"])
    assert json.loads(capsys.readouterr().out)["payoffs"]["Student"] == pytest.approx(4, abs=1e-3)
    main(["tree", "leduc", "--learn-mediator", "20"])
    assert json.loads(capsys.readouterr().out)["rounds"] == 20
    m = pytest.importorskip("interplay.mcp_server")
    assert sum(m.mediate_tree(hiring().to_spec())["payoffs"].values()) == pytest.approx(10)
    assert m.mediate_tree("kuhn", rounds=50)["rounds"] <= 50
    with pytest.raises(m.ToolError, match="give `rounds`"):
        m.mediate_tree("leduc")
