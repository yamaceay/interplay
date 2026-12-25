"""One proof for every tree solver, and a report that picks the solver."""
import itertools
import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.guide import _facts, _solvers
from interplay.proof import KINDS
from interplay.ranges import _proofs
from test_mediator import hiring
from test_ranges import cid, entry, some_tree
from test_tree import decisions, random_spec, subgames, value

FIELDS = {"equilibrium", "rules_out", "could_gain", "most", "share", "exact"}


def three(hidden=True):
    """Three players choose a side at the same time; the one who is alone wins."""
    def last(a, b):
        return {"player": "C", "info": "c", "actions": {c: {"payoffs": [float([a, b, c].count(x) == 1) for x in (a, b, c)]} for c in "lr"}}
    return ip.load_tree({"players": ["A", "B", "C"], "root": {"player": "A", "actions": {
        a: {"player": "B", "info": "b", "actions": {b: last(a, b) for b in "lr"}} for a in "lr"}}})


# ------------------------------------------------------------------- proofs
def test_every_solver_says_it_the_same_way():
    kuhn, cut = lib.kuhn_tree(), lib.kuhn_tree(house=0.05)
    learned, zero, advice, rough = ip.cfr(cut, 50, tol=0), ip.solve_zero_sum(kuhn), ip.mediator(cut), ip.learn_mediator(cut, 50, tol=0)
    slips, trust = (ip.trembling_hand(cut, 0.01, own)["equilibria"][0] for own in (True, False))
    found = {"Nash": learned, "extensive-form perfect": slips, "quasi-perfect": trust, "extensive-form correlated": rough,
             "subgame perfect": ip.subgame_perfect(cut)["equilibria"][0], "coarse correlated": ip.cfr(three(), 5, tol=0).get("joint")}
    for kind, r in [*found.items(), ("Nash", zero), ("extensive-form correlated", advice)]:
        if r is None:                                             # nothing left to gain, so no joint play either
            continue
        p = r["proof"]
        assert FIELDS <= set(p) <= FIELDS | {"weak_point"} and p["equilibrium"] == kind and p["rules_out"] == KINDS[kind]
        assert p["most"] == max(p["could_gain"].values()) >= 0 and p["exact"] == (p["most"] <= 4e-6)
    assert learned["proof"]["could_gain"] == learned["could_gain"] and not learned["proof"]["exact"]
    assert learned["proof"]["share"] == pytest.approx(learned["proof"]["most"] / 3.8)
    assert zero["gap"] == pytest.approx(sum(zero["proof"]["could_gain"].values()), abs=1e-12)
    assert slips["proof"]["most"] == slips["worst_regret"] and rough["proof"]["most"] == rough["gap"]
    assert rough["proof"]["weak_point"] == rough["weak_point"] and zero["proof"]["exact"] and "weak_point" not in zero["proof"]


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("seed", range(20))
def test_the_proof_of_subgame_perfection_finds_every_flaw(seed, hidden):
    """Random plans, most of them bad, against every deviation in every part that is a game of its own."""
    rng, n = np.random.default_rng(seed), 2 + seed % 2
    for k in itertools.count():
        spec = random_spec(np.random.default_rng((seed, k)), n, 3, hidden)
        if np.prod([len(a) for _, a in decisions(spec["root"]).values()]) <= 200:
            break
    tree, every = ip.load_tree(spec), decisions(spec["root"])
    plans = [{q: rng.dirichlet(np.ones(len(x.actions))) if rng.random() < 0.3 else np.eye(len(x.actions))[rng.integers(len(x.actions))]
              for q, x in enumerate(tree.infos)} for _ in range(6)]
    for plan, proof in zip(plans, _proofs(tree, plans)):
        said = {x.name: dict(zip(x.actions, plan[q])) for q, x in enumerate(tree.infos)}
        worst = np.zeros(n)
        for x, path in subgames(spec["root"]):
            now = value(x, said, path)
            for i, who in enumerate(spec["players"]):
                mine = [q for q, (p, _) in decisions(x, path).items() if p == who]
                for pick in itertools.product(*(every[q][1] for q in mine)):
                    worst[i] = max(worst[i], value(x, {**said, **dict(zip(mine, pick))}, path)[i] - now[i])
        assert proof["exact"] == (worst.max() <= 1e-6)
        for i, who in enumerate(spec["players"]):                 # one part at a time can only show less, but never nothing
            assert proof["could_gain"][who] <= worst[i] + 1e-9 and (proof["could_gain"][who] > 1e-9) == (worst[i] > 1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_equilibria_pass_their_own_proof(seed):
    for tree in (ip.load_tree(some_tree(700 + seed, 2 + seed % 2, 3, True)), lib.leduc_tree() if seed == 0 else hiring()):
        assert all(e["proof"]["exact"] for e in ip.subgame_perfect(tree)["equilibria"])


def test_old_names_still_work():
    threat = ip.empty_threats(lib.entry_tree())[0]["weak_point"]
    assert threat["could_gain"] == threat["gain"] == 3
    weak = ip.subgame_perfect(ip.load_tree(entry([1, 6])))["equilibria"][0]["weak_point"]
    assert weak["at"] == weak["from"] == "enter"
    split = ip.bargaining_solution(lib.chicken(), "nash", 0.8)
    assert split["favors"] == split["favours"]


# --------------------------------------------------------------- the report
@pytest.mark.parametrize("tree, solver, extras", [
    (lib.entry_tree(), "subgame_perfect", {"empty_threats"}),
    (ip.load_tree(entry([1, 6])), "subgame_perfect", {"empty_threats", "possible_play", "notes"}),
    (ip.load_tree(cid()), "subgame_perfect", {"empty_threats", "possible_play", "notes"}),
    (hiring(), "subgame_perfect", {"empty_threats", "after_mistakes", "mediator"}),
    (lib.kuhn_tree(), "solve_zero_sum", {"after_mistakes", "mediator"}),
    (lib.leduc_tree(), "solve_zero_sum", {"after_mistakes"}),
    (lib.leduc_tree(house=0.05, ranks=6), "cfr", set())])
def test_picks_the_solver_that_fits(tree, solver, extras):
    out = ip.analyze(tree)
    assert out["solver"] == solver and set(out) == {"tree", "solver", "why", "result", "solvers"} | extras
    fits = {s["solver"]: s["fits"] for s in out["solvers"]}
    assert fits[solver] and all(callable(getattr(ip, name)) for name in fits)
    json.dumps(out)
    text = ip.to_markdown(out)
    assert f"Solved with `{solver}`" in text and "proof (" in text and f"`{solver}` ✓" not in text


def test_facts_and_limits():
    assert _facts(lib.kuhn_tree())["joint_plans"] == 1728 == np.prod(lib.kuhn_tree().to_game().shape)
    for seed in range(15):
        tree = ip.load_tree(some_tree(800 + seed, 2 + seed % 2, 4, True))
        assert _facts(tree)["joint_plans"] == np.prod(tree.to_game().shape)
    from interplay.sequence import _Part
    assert _facts(lib.kuhn_tree())["_rows"] == _Part(lib.kuhn_tree()).rows_needed
    cut = lib.leduc_tree(house=0.05)
    assert _solvers(cut, _facts(cut))[0] == "subgame_perfect" and _solvers(cut, _facts(cut), 600)[0] == "cfr"


def test_what_it_calls_unfit_is_refused():
    for tree in (lib.entry_tree(), three(), lib.kuhn_tree(), hiring(), lib.leduc_tree(house=0.05, ranks=6)):
        fits = {s["solver"]: s["fits"] for s in ip.analyze(tree)["solvers"]}
        for name in ("solve_zero_sum", "trembling_hand", "mediator", "tree_sweep"):
            if not fits[name]:
                with pytest.raises(ValueError):
                    getattr(ip, name)(tree)


def test_learns_if_nothing_exact_is_found():
    """Only mixed play is stable among these three, and those plans are only searched for two."""
    def last(a, b):
        return {"player": "C", "info": "c", "actions": {c: {"payoffs": [float(a == b), float(b == c), float(c != a)]} for c in "lr"}}
    tree = ip.load_tree({"players": ["A", "B", "C"], "root": {"player": "A", "actions": {
        a: {"player": "B", "info": "b", "actions": {b: last(a, b) for b in "lr"}} for a in "lr"}}})
    assert ip.subgame_perfect(tree)["equilibria"] == []
    out = ip.analyze(tree)
    assert out["solver"] == "cfr" and "found nothing" in out["why"] and out["result"]["proof"]["most"] < 0.01
    assert "approximate" in ip.to_markdown(out) or out["result"]["proof"]["exact"]


def test_small_corners():
    for spec in ({"players": ["A"], "root": {"payoffs": [1]}},
                 {"players": ["A"], "root": {"player": "A", "actions": {"a": {"payoffs": [1]}, "b": {"payoffs": [2]}}}},
                 {"players": ["A", "B"], "root": {"chance": {"x": {"prob": 1, "then": {"payoffs": [1, 1]}}}}}):
        assert "proof (" in ip.to_markdown(ip.analyze(ip.load_tree(spec)))
    kind = ip.analyze(lib.ultimatum_tree().with_traits(guilt=1.5))
    assert any("guilt" in n for n in kind["notes"])


def test_interfaces(tmp_path, capsys):
    from interplay.__main__ import main
    path = tmp_path / "t.json"
    path.write_text(json.dumps(entry([1, 6])))
    main(["analyze", str(path)])
    out = capsys.readouterr().out
    assert out.startswith("# Game tree: New vs Old") and "Questions that would settle it" in out
    main(["demo", "kuhn", "--json"])
    assert json.loads(capsys.readouterr().out)["solver"] == "solve_zero_sum"
    main(["demo", "list"])
    assert {"kuhn:", "chicken:"} <= set(capsys.readouterr().out.split())
    with pytest.raises(SystemExit):
        main(["eliminate", str(path)])
    assert "this is a game tree" in capsys.readouterr().err
    m = pytest.importorskip("interplay.mcp_server")
    assert m.analyze_tree("kuhn")["solver"] == "solve_zero_sum" and "# Game tree" in m.analyze_tree("entry", format="markdown")["markdown"]
