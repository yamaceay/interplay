"""Game trees, checked against a separate brute-force solver working on the nested description."""
import itertools
import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.spec import SpecError


# ------------------------------------------------------------- brute force
def random_spec(rng, n, depth, hidden, ints=True):
    count = itertools.count()

    def end():
        return {"payoffs": [float(x) for x in (rng.integers(0, 6, n) if ints else rng.normal(size=n))]}

    def node(d, banned=None):
        if d == 0 or rng.random() < 0.15:
            return end()
        names = [f"m{k}" for k in range(rng.integers(2, 4 if d == 1 else 3))]
        if rng.random() < 0.2:
            p = rng.dirichlet(np.ones(len(names)))
            return {"chance": {a: {"prob": float(q), "then": node(d - 1)} for a, q in zip(names, p)}}
        i = int(rng.integers(n))
        if hidden and d > 1 and rng.random() < 0.6:                # the next player does not see this move
            j = int(rng.choice([x for x in range(n) if x != i]))
            info = f"info{next(count)}"
            return {"player": f"P{i}", "actions": {
                a: {"player": f"P{j}", "info": info, "actions": {b: node(d - 2) for b in ("x", "y")}} for a in names}}
        return {"player": f"P{i}", "actions": {a: node(d - 1) for a in names}}
    root = node(depth)
    while "payoffs" in root:
        root = node(depth)
    return {"players": [f"P{i}" for i in range(n)], "root": root}


def decisions(x, path=()):
    """{situation: (player, actions)} below a nested node."""
    out = {}
    for a, y in below(x):
        out.update(decisions(y, (*path, a)))
    if "player" in x:
        out[label(x, path)] = (x["player"], list(x["actions"]))
    return out


def label(x, path):
    return x.get("info") or ("after " + " > ".join(path) if path else "start")


def below(x):
    if "chance" in x:
        return [(a, b["then"]) for a, b in x["chance"].items()]
    return list(x.get("actions", {}).items())


def value(x, plan, path=()):
    if "payoffs" in x:
        return np.array(x["payoffs"])
    if "chance" in x:
        return sum(b["prob"] * value(b["then"], plan, (*path, a)) for a, b in x["chance"].items())
    said = plan[label(x, path)]
    said = said if isinstance(said, dict) else {said: 1.0}
    return sum(p * value(x["actions"][a], plan, (*path, a)) for a, p in said.items() if p > 0)


def subgames(root):
    """Subtrees whose situations do not occur outside of them."""
    where = {}

    def walk(x, path):
        if "player" in x:
            where.setdefault(label(x, path), []).append(path)
        for a, y in below(x):
            walk(y, (*path, a))
    walk(root, ())

    def pick(x, path):
        if "payoffs" in x:
            return
        if all(p[:len(path)] == path for q in decisions(x, path) for p in where[q]):
            yield x, path
        for a, y in below(x):
            yield from pick(y, (*path, a))
    return list(pick(root, ()))


def is_subgame_perfect(spec, parts, plan, tol=1e-7):
    for x, path in parts:
        now = value(x, plan, path)
        for i, who in enumerate(spec["players"]):
            mine = {q: acts for q, (p, acts) in decisions(x, path).items() if p == who}
            for change in itertools.product(*mine.values()):
                if value(x, {**plan, **dict(zip(mine, change))}, path)[i] > now[i] + tol:
                    return False
    return True


def flat(eq):
    return {q: a for said in eq["plan"].values() for q, a in said.items()}


def small(seed, n, depth, hidden, ints=True):
    rng = np.random.default_rng(seed)
    while True:
        spec = random_spec(rng, n, depth, hidden, ints)
        every = decisions(spec["root"])
        if np.prod([len(a) for _, a in every.values()]) <= 300:
            return spec, every


@pytest.mark.parametrize("n, hidden", [(2, False), (3, False), (2, True), (3, True)])
@pytest.mark.parametrize("seed", range(12))
def test_subgame_perfect_matches_brute_force(n, hidden, seed):
    spec, every = small(seed, n, 3, hidden)
    parts = subgames(spec["root"])
    out = ip.subgame_perfect(ip.load_tree(spec))
    assert not out["truncated"]
    found = [flat(e) for e in out["equilibria"]]
    for eq, plan in zip(out["equilibria"], found):
        full = {**{q: acts[-1] for q, (_, acts) in every.items()}, **plan}      # left out = any action does
        assert is_subgame_perfect(spec, parts, full)
        assert list(eq["payoffs"].values()) == pytest.approx(value(spec["root"], full))
        assert sum(o["prob"] for o in eq["outcomes"]) == pytest.approx(1)
    for acts in itertools.product(*[a for _, a in every.values()]):
        plan = dict(zip(every, acts))
        if is_subgame_perfect(spec, parts, plan):
            assert any(all(plan[q] == a for q, a in f.items()) for f in found)


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("seed", range(10))
def test_table_and_empty_threats(hidden, seed):
    spec, every = small(100 + seed, 2, 3, hidden)
    tree, parts = ip.load_tree(spec), subgames(spec["root"])
    game = tree.to_game()

    def read(profile):
        plan = {}
        for who, text in zip(spec["players"], profile):
            mine = [q for q, (p, _) in every.items() if p == who]
            if ": " in text:
                plan.update(x.split(": ") for x in text.split("; "))
            elif len(mine) == 1:
                plan[mine[0]] = text
        return plan
    empty = [e["profile"] for e in ip.empty_threats(tree)]
    for p in np.ndindex(*game.shape):
        labels = game.profile_label(p)
        plan = read(labels)
        missing = [q for q in every if q not in plan]
        full = [{**plan, **dict(zip(missing, acts))} for acts in itertools.product(*[every[q][1] for q in missing])]
        assert value(spec["root"], full[0]) == pytest.approx(game.U[p])
        if p in ip.pure_nash(game):
            perfect = any(is_subgame_perfect(spec, parts, f) for f in full)
            assert (list(labels) in empty) == (not perfect)
        else:
            assert list(labels) not in empty


@pytest.mark.parametrize("what", ["theta", "envy", "guilt"])
@pytest.mark.parametrize("seed", range(8))
def test_sweep_matches_single_levels(what, seed):
    spec, _ = small(200 + seed, 2 + seed % 2, 4, False, ints=seed % 4 < 2)
    tree = ip.load_tree(spec)
    vary = ["P0"] if seed % 2 else None
    out = ip.tree_sweep(tree, what, -0.5, 1.2, theta=0.1, envy=0.3, guilt=0.2, vary=vary)
    assert [s["from"] for s in out["segments"][1:]] == out["thresholds"]
    for t in np.linspace(-0.4987, 1.1987, 40):
        level = {"theta": [0.1] * tree.n, "envy": [0.3] * tree.n, "guilt": [0.2] * tree.n}
        level[what] = [t if vary is None or i == 0 else x for i, x in enumerate(level[what])]
        here = {json.dumps(e["plan"]) for e in ip.subgame_perfect(tree.with_traits(**level))["equilibria"]}
        segment = next(s for s in out["segments"] if t <= s["to"])
        assert {json.dumps(e["plan"]) for e in segment["equilibria"]} == here


# ------------------------------------------------------------------ by hand
def test_ultimatum_threat():
    tree = lib.ultimatum_tree()
    eq, = ip.subgame_perfect(tree)["equilibria"]
    assert eq["payoffs"] == {"Proposer": 8, "Responder": 2}
    threat = next(e for e in ip.empty_threats(tree) if e["profile"][0] == "Fair")
    assert threat["weak_point"] == {"player": "Responder", "at": "after Greedy", "says": "Refuse", "would_do": "Accept",
                                    "gain": 2, "could_gain": 2}
    # envious responders mean it: 2 - 6 * envy < 0
    out = ip.tree_sweep(tree, "envy")
    assert out["thresholds"] == pytest.approx([1 / 3])
    assert [s["equilibria"][0]["payoffs"]["Proposer"] for s in out["segments"]] == [8, 5]
    eq, = ip.subgame_perfect(tree.with_traits(envy=0.5))["equilibria"]
    assert eq["payoffs"] == {"Proposer": 5, "Responder": 5}


def test_entry():
    tree = lib.entry_tree()
    assert ip.subgame_perfect(tree)["equilibria"][0]["payoffs"] == {"Newcomer": 4, "Incumbent": 4}
    assert [e["profile"] for e in ip.empty_threats(tree)] == [["Stay out", "Fight"]]


def test_centipede():
    # taking now beats passing to somebody who takes next, however long the pot could grow
    for rounds in (1, 4, 6, 9):
        eq, = ip.subgame_perfect(lib.centipede_tree(rounds))["equilibria"]
        assert eq["payoffs"] == {"Ann": 3, "Bob": 0}
    # last mover: 8 + 5t against 7 + 7t, so passing pays above theta = 1/2, and then all the way up
    out = ip.tree_sweep(lib.centipede_tree())
    assert out["thresholds"] == pytest.approx([0.5])
    assert out["segments"][1]["equilibria"][0]["payoffs"] == {"Ann": 7, "Bob": 7}


def test_poker():
    # Bob calls so that a low card is indifferent: -2c + (1 - c) = -1, c = 2/3.
    # Ann bluffs so that Bob is indifferent: 2b - 2 = -(1 + b), b = 1/3. Worth 1/3 to Ann.
    out = ip.subgame_perfect(lib.poker_tree())
    eq, = out["equilibria"]
    assert not out["perfect_information"]
    assert eq["plan"]["Ann"]["after High card"] == "Bet"
    assert eq["plan"]["Ann"]["after Low card"]["Bet"] == pytest.approx(1 / 3)
    assert eq["plan"]["Bob"]["Ann bets"]["Call"] == pytest.approx(2 / 3)
    assert eq["payoffs"]["Ann"] == pytest.approx(1 / 3)
    assert ip.empty_threats(lib.poker_tree()) == []


def test_hidden_move_is_the_simultaneous_game():
    pd = lib.prisoners_dilemma()
    root = {"player": "Row", "actions": {a: {"player": "Col", "info": "Col moves", "actions": {
        b: {"payoffs": pd.U[i, j].tolist()} for j, b in enumerate(pd.strategies[1])}} for i, a in enumerate(pd.strategies[0])}}
    game = ip.load_tree({"players": ["Row", "Col"], "root": root}).to_game()
    assert np.array_equal(game.U, pd.U) and game.strategies == pd.strategies


def test_round_trip_and_traits():
    for make in lib.TREES.values():
        tree = make()
        again = ip.load_tree(json.loads(json.dumps(tree.to_spec())))
        assert np.array_equal(again.U, tree.U) and again.infos == tree.infos
    felt = lib.ultimatum_tree().with_traits(0.1, envy=0.5, guilt=0.2)
    assert felt.to_game().U == pytest.approx(ip.with_traits(lib.ultimatum_tree().to_game(), 0.1, envy=0.5, guilt=0.2).U)
    eq = ip.subgame_perfect(felt)["equilibria"][0]
    assert eq["payoffs"] != eq["adjusted_payoffs"]
    assert "guilt of 1 or more" in ip.subgame_perfect(lib.entry_tree().with_traits(guilt=1))["notes"][0]


def test_three_at_once_says_what_was_not_searched():
    def ask(k, past):
        if k == 3:
            return {"payoffs": [float(sum(past) == 1 and x) for x in past]}
        return {"player": "ABC"[k], "info": f"{'ABC'[k]} moves", "actions": {a: ask(k + 1, (*past, a == "in")) for a in ("in", "out")}}
    out = ip.subgame_perfect(ip.load_tree({"players": list("ABC"), "root": ask(0, ())}))
    assert out["equilibria"] and "only pure" in out["notes"][0]


def test_too_many_ties_is_reported():
    root = {"payoffs": [0, 0]}
    for k in range(9):
        root = {"player": "AB"[k % 2], "actions": {"a": root, "b": {"payoffs": [0, 0]}}}
    tree = ip.load_tree({"players": ["A", "B"], "root": root})
    out = ip.subgame_perfect(tree)
    assert out["truncated"] and len(out["equilibria"]) == 200
    for f in (ip.empty_threats, ip.tree_sweep):
        with pytest.raises(ValueError, match="too many ties"):
            f(tree)


END = {"payoffs": [1, 2]}


@pytest.mark.parametrize("root, msg", [
    ({"payoffs": [1]}, "2 finite numbers"),
    ({"payoffs": [1, float("nan")]}, "2 finite numbers"),
    ({"payoffs": {"A": 1}}, "exactly the players"),
    ({"player": "C", "actions": {"x": END}}, "must be one of"),
    ({"player": "A", "actions": {}}, "non-empty"),
    ({"player": "A", "action": {"x": END}}, "needs 'payoffs'"),
    ({"player": "A", "actions": {"x": END}, "prob": 1}, "unexpected"),
    ({"chance": {"x": {"prob": 0.4, "then": END}}}, "sum to 0.4"),
    ({"chance": {"x": {"prob": 1, "then": END}, "y": {"prob": 0, "then": END}}}, "above 0"),
    ({"chance": {"x": END}}, "needs 'prob'"),
    ({"player": "A", "actions": {"x": 3}}, "x: expected an object"),
    ({"player": "A", "actions": {"x": {"player": "B", "info": "i", "actions": {"l": END}},
                                 "y": {"player": "B", "info": "i", "actions": {"r": END}}}}, "same actions"),
    ({"player": "A", "actions": {"x": {"player": "A", "info": "i", "actions": {"l": END}},
                                 "y": {"player": "A", "info": "i", "actions": {"l": END}}}}, "perfect recall"),
    ({"player": "A", "info": "i", "actions": {"x": {"player": "A", "info": "i", "actions": {"x": END}}}}, "perfect recall"),
])
def test_bad_trees(root, msg):
    with pytest.raises(SpecError, match=msg):
        ip.load_tree({"players": ["A", "B"], "root": root})


def test_bad_arguments():
    for bad in (None, [], {"players": ["A"]}, {"players": [], "root": END}, {"players": ["A", "A"], "root": END}):
        with pytest.raises(SpecError):
            ip.load_tree(bad)
    deep = END
    for _ in range(300):
        deep = {"player": "A", "actions": {"x": deep}}
    with pytest.raises(SpecError, match="too big"):
        ip.load_tree({"players": ["A", "B"], "root": deep})
    with pytest.raises(ValueError, match="nothing is hidden"):
        ip.tree_sweep(lib.poker_tree())
    for kw in ({"what": "pride"}, {"low": 2}, {"vary": ["Nobody"]}):
        with pytest.raises(ValueError):
            ip.tree_sweep(lib.entry_tree(), **kw)


def test_a_tree_without_choices():
    out = ip.subgame_perfect(ip.load_tree({"players": ["A", "B"], "root": END}))
    assert out["equilibria"][0]["payoffs"] == {"A": 1, "B": 2}


# ------------------------------------------------------------------ interfaces
def test_command_line(tmp_path, capsys):
    from interplay.__main__ import main

    def run(*args):
        main(["tree", *args])
        return capsys.readouterr().out
    assert "ultimatum" in run("list")
    path = tmp_path / "tree.json"
    path.write_text(json.dumps(lib.entry_tree().to_spec()))
    out = json.loads(run(str(path)))
    assert out["equilibria"][0]["payoffs"] == {"Newcomer": 4, "Incumbent": 4} and len(out["empty_threats"]) == 1
    assert json.loads(run("ultimatum", "--sweep", "0", "1", "--what", "envy", "--vary", "1"))["thresholds"] == [pytest.approx(1 / 3)]
    table = json.loads(run("entry", "--table", "--envy", "0", "0.5"))
    assert np.allclose(ip.load_game(table)[0].U, lib.entry_tree().with_traits(envy=[0, 0.5]).to_game().U)
    path.write_text('{"players": ["A"], "root": {}}')
    with pytest.raises(SystemExit):
        main(["tree", str(path)])
    assert "needs 'payoffs'" in capsys.readouterr().err


def test_big_tree_still_solved_when_the_table_is_too_big():
    from interplay.tree import _report

    def grow(d):
        return {"payoffs": [d, 1]} if d == 0 else {"player": "AB"[d % 2], "actions": {a: grow(d - 1) for a in "xyz"}}
    rng = np.random.default_rng(0)
    tree = ip.load_tree({"players": ["A", "B"], "root": grow(6)})
    tree.U[:] = rng.normal(size=tree.U.shape)
    tree.material[:] = tree.U
    out = _report(tree)
    assert len(out["equilibria"]) == 1 and out["empty_threats"] is None and "too big" in out["notes"][0]


def test_mcp_tools():
    m = pytest.importorskip("interplay.mcp_server")
    out = m.solve_tree("ultimatum", as_game=True)
    assert out["equilibria"][0]["payoffs"] == {"Proposer": 8, "Responder": 2} and out["empty_threats"]
    assert len(m.find_equilibria(out["game"])["pure_nash"]) == 3
    assert m.tree_sweep_tool(lib.ultimatum_tree().to_spec(), "envy")["thresholds"] == [pytest.approx(1 / 3)]
    for call in (lambda: m.solve_tree("chess"), lambda: m.solve_tree({"players": ["A"]}), lambda: m.tree_sweep_tool("poker")):
        with pytest.raises(m.ToolError):
            call()
