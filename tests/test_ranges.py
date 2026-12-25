"""Trees with [low, high] payoffs, checked with linear programs and end by end on the nested description."""
import copy
import itertools
import json

import numpy as np
import pytest
from scipy.optimize import linprog

import interplay as ip
from interplay import library as lib
from interplay.spec import SpecError
from test_tree import below, decisions, label, random_spec, subgames


def with_ranges(spec, rng, share=0.6, wide=4):
    """Turn some payoffs into ranges."""
    spec = copy.deepcopy(spec)

    def walk(x):
        if "payoffs" in x:
            x["payoffs"] = [[v, v + float(rng.integers(1, wide))] if rng.random() < share else v for v in x["payoffs"]]
        for _, y in below(x):
            walk(y)
    walk(spec["root"])
    return spec


def some_tree(seed, n, depth, hidden, plans=300):
    for k in itertools.count():
        rng = np.random.default_rng((seed, k))
        spec = random_spec(rng, n, depth, hidden)
        if 1 < np.prod([len(a) for _, a in decisions(spec["root"]).values()]) <= plans:
            return with_ranges(spec, rng)


def ends(x, path=()):
    return [(path, x["payoffs"])] if "payoffs" in x else [e for a, y in below(x) for e in ends(y, (*path, a))]


def chances(x, plan, path=()):
    """{end: probability}"""
    if "payoffs" in x:
        return {path: 1.0}
    out = {}
    odds = {a: b["prob"] for a, b in x["chance"].items()} if "chance" in x else plan[label(x, path)]
    for a, y in below(x):
        for e, p in chances(y, plan, (*path, a)).items():
            out[e] = out.get(e, 0.0) + odds.get(a, 0.0) * p
    return out


def nodes(x, path=()):
    return [(path, x)] + [e for a, y in below(x) for e in nodes(y, (*path, a))]


# ------------------------------------------------------------- possible_play
@pytest.mark.parametrize("seed", range(30))
def test_exactly_what_linear_programs_say(seed):
    """For every pure plan: are there payoffs in the ranges that make it subgame perfect?"""
    n = 2 + seed % 2
    spec = some_tree(seed, n, 3 + seed % 2, False, plans=150)
    out = ip.possible_play(ip.load_tree(spec))
    assert out["exact"]
    all_ends = ends(spec["root"])
    var = {(e, i): r for r, (e, i) in enumerate(itertools.product([e for e, _ in all_ends], range(n)))}
    bounds = [tuple(v) if isinstance(v, list) else (v, v) for _, pay in all_ends for v in pay]
    every = decisions(spec["root"])
    where = [(p, x) for p, x in nodes(spec["root"]) if "player" in x]

    def row(x, path, plan, i):
        r = np.zeros(len(var))
        for e, p in chances(x, plan, path).items():
            r[var[e, i]] += p
        return r
    possible, reached = {q: set() for q in every}, set()
    regret = {(q, a): -np.inf for q, (_, acts) in every.items() for a in acts}
    low, high = np.full(n, np.inf), np.full(n, -np.inf)
    for pick in itertools.product(*(acts for _, acts in every.values())):
        plan = {q: {a: 1.0} for q, a in zip(every, pick)}
        worth, rules = {}, {}                                     # rules[path]: chosen action at least as good
        for path, x in where:
            i, q = spec["players"].index(x["player"]), label(x, path)
            worth[q] = {a: row(y, (*path, a), plan, i) for a, y in below(x)}
            (said,) = plan[q]
            rules[path] = [r - worth[q][said] for a, r in worth[q].items() if a != said]

        def solve(objective, inside):
            A = [r for path, rs in rules.items() if inside(path) for r in rs]
            res = linprog(objective, A_ub=np.array(A) if A else None, b_ub=np.zeros(len(A)) if A else None, bounds=bounds)
            return res.fun if res.status == 0 else None
        for path, x in where:
            q = label(x, path)
            (said,) = plan[q]
            if solve(np.zeros(len(var)), lambda p: p[:len(path)] == path) is not None:
                possible[q].add(said)
            for a, b in itertools.permutations(worth[q], 2):      # how much better than a can b be, if all play well below?
                best = solve(worth[q][a] - worth[q][b], lambda p: p[:len(path)] == path and p != path)
                if best is not None:
                    regret[q, a] = max(regret[q, a], -best)
        for i in range(n):
            r = row(spec["root"], (), plan, i)
            a, b = solve(r, lambda p: True), solve(-r, lambda p: True)
            if a is not None:
                low[i], high[i] = min(low[i], a), max(high[i], -b)
                reached |= {e for e, p in chances(spec["root"], plan).items() if p > 0}
    for q, (who, acts) in every.items():
        said = out["moves"][who][q]
        assert set(said["possible"]) == possible[q]
        sure = [a for a in acts if regret[q, a] <= 1e-7]
        assert said["certain"] == (sure[0] if sure else None)
    assert {tuple(o["path"]) for o in out["outcomes"]} == reached
    assert np.array(list(out["payoffs"].values())) == pytest.approx(np.c_[low, high])
    assert out["settled"] == all(m["certain"] for p in out["moves"].values() for m in p.values())


def cid():
    """Bob's choice is open, but Ann only goes in if he takes X. Passing plain ranges up would say
    that Cid can get 9 after 'go'."""
    return {"players": ["Ann", "Bob", "Cid"], "root": {"player": "Cid", "actions": {
        "stop": {"payoffs": [0, 0, 7]},
        "go": {"player": "Ann", "actions": {
            "out": {"payoffs": [5, 0, 0]},
            "in": {"player": "Bob", "actions": {"X": {"payoffs": [10, [0, 5], 1]}, "Y": {"payoffs": [0, [4, 9], 9]}}}}}}}}


def test_values_that_hang_together():
    out = ip.possible_play(ip.load_tree(cid()))
    assert out["moves"]["Cid"] == {"start": {"certain": "stop", "possible": ["stop"]}}
    assert out["moves"]["Ann"]["after go"] == {"certain": None, "possible": ["out", "in"]}
    assert out["payoffs"] == {"Ann": [0, 0], "Bob": [0, 0], "Cid": [7, 7]} and not out["settled"]


def entry(share):
    return {"players": ["New", "Old"], "root": {"player": "New", "actions": {
        "stay out": {"payoffs": [0, 10]},
        "enter": {"player": "Old", "actions": {"share": {"payoffs": [4, share]}, "fight": {"payoffs": [-3, 2]}}}}}}


def test_questions_and_robustness_in_plain_cases():
    sure = ip.load_tree(entry([3, 6]))
    out = ip.possible_play(sure)
    assert out["settled"] and out["questions"] == [] and out["payoffs"] == {"New": [4, 4], "Old": [3, 6]}
    eq, = ip.subgame_perfect(sure)["equilibria"]
    assert eq["robust"] and eq["payoff_ranges"] == {"New": [4, 4], "Old": [3, 6]} and "weak_point" not in eq
    open_ = ip.load_tree(entry([1, 6]))
    out = ip.possible_play(open_)
    assert out["moves"]["Old"]["after enter"] == {"certain": None, "possible": ["share", "fight"]}
    assert out["questions"][-1] == ("How good is 'share' for Old (after enter)? Somewhere from 1 to 6. "
                                    "From 2 on it is certainly the best move. Below 2 it certainly isn't.")
    eq, = ip.subgame_perfect(open_)["equilibria"]
    assert not eq["robust"] and eq["weak_point"] == {"player": "Old", "at": "enter", "from": "enter", "could_gain": 1}


def test_single_numbers_work_too():
    out = ip.possible_play(lib.entry_tree())
    assert out["exact"] and out["settled"]
    assert "robust" not in ip.subgame_perfect(lib.entry_tree())["equilibria"][0]


def test_much_luck_becomes_approximate(monkeypatch):
    spec = {"players": ["A", "B"], "root": {"chance": {f"c{k}": {"prob": 0.25, "then": {"player": "A", "actions": {
        "l": {"payoffs": [[0, 2], k]}, "r": {"payoffs": [1, 5]}}}} for k in range(4)}}}
    good = ip.possible_play(ip.load_tree(spec))
    monkeypatch.setattr("interplay.ranges.MAX_BOXES", 3)
    rough = ip.possible_play(ip.load_tree(spec))
    assert good["exact"] and not rough["exact"]
    assert rough["moves"] == good["moves"] and rough["outcomes"] == good["outcomes"] and rough["payoffs"] == good["payoffs"]


# ---------------------------------------------------------------- robustness
@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("seed", range(25))
def test_robust_means_nobody_can_gain_whatever_the_payoffs(seed, hidden):
    n = 2 + seed % 2
    spec = some_tree(100 + seed, n, 3 + (not hidden), hidden)
    every, pays = decisions(spec["root"]), dict(ends(spec["root"]))
    out = ip.subgame_perfect(ip.load_tree(spec))
    for eq in out["equilibria"]:
        plan = {q: {a: 1 / len(acts) for a in acts} for q, (_, acts) in every.items()}
        for mine in eq["plan"].values():
            plan.update({q: a if isinstance(a, dict) else {a: 1.0} for q, a in mine.items()})
        worst = 0.0
        for x, path in subgames(spec["root"]):
            here = chances(x, plan, path)
            inside = decisions(x, path)
            for i, who in enumerate(spec["players"]):
                mine = [q for q, (p, _) in inside.items() if p == who]
                for pick in itertools.product(*(every[q][1] for q in mine)):
                    there = chances(x, {**plan, **{q: {a: 1.0} for q, a in zip(mine, pick)}}, path)
                    gain = 0.0
                    for e in here:                                # the worst payoff for each end on its own
                        lo, hi = v if isinstance(v := pays[e][i], list) else (v, v)
                        d = there[e] - here[e]
                        gain += d * (hi if d > 0 else lo)
                    worst = max(worst, gain)
        assert eq["robust"] == (worst < 1e-6)
        if not eq["robust"]:
            assert 0 < eq["weak_point"]["could_gain"] <= worst + 1e-9
        total = chances(spec["root"], plan)
        for i, who in enumerate(spec["players"]):
            assert eq["payoff_ranges"][who] == pytest.approx(
                [sum(p * (v[k] if isinstance(v := pays[e][i], list) else v) for e, p in total.items()) for k in (0, 1)])


def test_shared_ends_cancel_out():
    """Bob's payoff after 'bad luck' is wide open, but it does not depend on what he does."""
    spec = {"players": ["Ann", "Bob"], "root": {"player": "Ann", "actions": {a: {"player": "Bob", "info": "?", "actions": {
        "l": {"payoffs": [1, [0, 9]]} if a == "bad" else {"payoffs": [2, 1]},
        "r": {"payoffs": [1, 1]} if a == "bad" else {"payoffs": [2, 0]}}} for a in ("good", "bad")}}}
    eq = next(e for e in ip.subgame_perfect(ip.load_tree(spec))["equilibria"] if e["plan"]["Ann"]["start"] == "good")
    assert eq["robust"]


# -------------------------------------------------------- formats and traits
def test_reading_and_writing():
    spec = cid()
    tree = ip.load_tree(spec)
    assert tree.has_ranges and tree.to_spec() == spec
    game = ip.load_tree(entry([1, 6])).to_game()
    assert game.has_intervals and (game.U_low <= game.U).all() and (game.U_high - game.U_low).max() == 5
    assert not ip.load_tree(entry([3, 3])).has_ranges
    for bad, why in (([6, 1], "a range is"), ([1, 2, 3], "can be a range"), ([1, None], "can be a range"), ("x", "can be a range"),
                     ([1, float("inf")], "can be a range"), ([True, 2], "can be a range")):
        with pytest.raises(SpecError, match=why):
            ip.load_tree(entry(bad))


@pytest.mark.parametrize("seed", range(8))
def test_traits_never_promise_too_much(seed):
    spec = some_tree(300 + seed, 2, 3, False)
    traits = dict(envy=0.7, guilt=0.3) if seed % 2 else dict(theta=0.5)
    out = ip.possible_play(ip.load_tree(spec).with_traits(**traits))
    assert not out["exact"] and "adjusted_payoffs" in out
    rng = np.random.default_rng(seed)
    for _ in range(40):
        one = copy.deepcopy(spec)
        for _, pay in ends(one["root"]):
            pay[:] = [float(rng.choice([*v, rng.uniform(*v)])) if isinstance(v, list) else v for v in pay]
        for eq in ip.subgame_perfect(ip.load_tree(one).with_traits(**traits))["equilibria"]:
            for who, mine in eq["plan"].items():
                for q, a in mine.items():
                    assert a in out["moves"][who][q]["possible"]
                lo, hi = out["adjusted_payoffs"][who]
                assert lo - 1e-9 <= eq["adjusted_payoffs"][who] <= hi + 1e-9


def test_everybody_else_says_midpoints(tmp_path, capsys):
    tree = ip.load_tree(entry([1, 6]))
    said = "payoffs given as ranges are taken at their midpoints"
    assert said in ip.subgame_perfect(tree)["notes"] and said in ip.cfr(tree, 10)["notes"]
    assert said in ip.trembling_hand(tree)["notes"] and said in ip.tree_sweep(tree)["note"]
    with pytest.raises(ValueError, match="nothing is hidden"):
        ip.possible_play(lib.kuhn_tree())
    from interplay.__main__ import main
    path = tmp_path / "t.json"
    path.write_text(json.dumps(entry([1, 6])))
    main(["tree", str(path)])
    assert json.loads(capsys.readouterr().out)["possible_play"]["settled"] is False
    m = pytest.importorskip("interplay.mcp_server")
    got = m.solve_tree(entry([3, 6]), as_game=True)
    assert got["possible_play"]["settled"] and got["equilibria"][0]["robust"] and got["game"]
