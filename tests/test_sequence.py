"""The sequence form against published values, the payoff table and all pure plans of a brute-force solver."""
import itertools
import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.sequence import _lemke, _Part
from interplay.tree import _describe
from test_tree import flat, is_subgame_perfect, random_spec, small, subgames, value


def zero_sum(x, total=0.0):
    if "payoffs" in x:
        return {"payoffs": [x["payoffs"][0], total - x["payoffs"][0]]}
    if "chance" in x:
        return {"chance": {a: {**b, "then": zero_sum(b["then"], total)} for a, b in x["chance"].items()}}
    return {**x, "actions": {a: zero_sum(y, total) for a, y in x["actions"].items()}}


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("seed", range(20))
def test_matches_table_and_nobody_can_do_better(hidden, seed):
    spec, every = small(300 + seed, 2, 3 + seed % 2, hidden, ints=seed % 3 > 0)
    total = float(seed % 4)
    spec["root"] = zero_sum(spec["root"], total)
    tree = ip.load_tree(spec)
    out = ip.solve_zero_sum(tree)
    v = np.array(list(out["value"].values()))
    assert v.sum() == pytest.approx(total) and list(out["payoffs"].values()) == pytest.approx(v)
    assert out["gap"] < 1e-7
    table = tree.to_game()
    assert v[0] == pytest.approx(ip.maxmin(table, 0)[1], abs=1e-7)
    full = {**{q: acts[-1] for q, (_, acts) in every.items()}, **flat(out)}
    for i, who in enumerate(spec["players"]):
        mine = {q: acts for q, (p, acts) in every.items() if p == who}
        for change in itertools.product(*mine.values()):
            assert value(spec["root"], {**full, **dict(zip(mine, change))})[i] <= v[i] + 1e-7


def test_kuhn_poker():
    out = ip.solve_zero_sum(lib.kuhn_tree())
    assert out["value"]["Ann"] == pytest.approx(-1 / 18)
    # Kuhn (1950): Bob's optimal plan is unique; Ann bets a king three times as often as a jack
    bob, ann = out["plan"]["Bob"], out["plan"]["Ann"]

    def p(said, move):
        return float(said == move) if isinstance(said, str) else said.get(move, 0.0)
    assert p(bob["J after check"], "bet") == pytest.approx(1 / 3)
    assert p(bob["Q after bet"], "call") == pytest.approx(1 / 3)
    assert p(bob["K after check"], "bet") == p(bob["K after bet"], "call") == pytest.approx(1)
    assert p(bob["J after bet"], "call") == p(bob["Q after check"], "bet") == pytest.approx(0)
    bluff = p(ann["J to start"], "bet")
    assert bluff <= 1 / 3 + 1e-9 and p(ann["K to start"], "bet") == pytest.approx(3 * bluff)
    assert p(ann["Q after check bet"], "call") == pytest.approx(bluff + 1 / 3)


def test_leduc_poker():
    tree = lib.leduc_tree()
    assert len(tree.infos) == 288                       # as in the literature
    out = ip.solve_zero_sum(tree)
    assert out["value"]["Ann"] == pytest.approx(-0.0856, abs=1e-4) and out["gap"] < 1e-7
    eq, = ip.subgame_perfect(tree)["equilibria"]
    assert eq["payoffs"]["Ann"] == pytest.approx(out["value"]["Ann"])


def test_agrees_with_subgame_perfect_on_one_card_poker():
    eq, = ip.subgame_perfect(lib.poker_tree())["equilibria"]
    out = ip.solve_zero_sum(lib.poker_tree())
    assert out["value"]["Ann"] == pytest.approx(1 / 3)
    assert out["plan"]["Ann"]["after Low card"] == pytest.approx(eq["plan"]["Ann"]["after Low card"])


def test_pure_spite_is_zero_sum():
    # theta = -1: both only care about the difference
    out = ip.solve_zero_sum(lib.ultimatum_tree().with_traits(-1))
    assert out["value"] == pytest.approx({"Proposer": 0, "Responder": 0})
    assert "adjusted_payoffs" in out


def test_what_it_does_not_do():
    with pytest.raises(ValueError, match="add up to the same number"):
        ip.solve_zero_sum(lib.ultimatum_tree())
    with pytest.raises(ValueError, match="exactly 2 players"):
        ip.solve_zero_sum(ip.load_tree({"players": ["A"], "root": {"payoffs": [1]}}))
    assert ip.solve_zero_sum(ip.load_tree({"players": ["A", "B"], "root": {"payoffs": [1, 2]}}))["value"] == {"A": 1, "B": 2}


# ------------------------------------------- zero-sum parts of other trees
@pytest.mark.parametrize("seed", range(25))
def test_zero_sum_parts_of_random_trees(seed, monkeypatch):
    """With tables all but forbidden, the linear program has to do every hidden part."""
    spec, every = small(500 + seed, 2, 4, True, ints=seed % 2 > 0)
    spec["root"] = zero_sum(spec["root"], 1.0)
    tree, parts = ip.load_tree(spec), subgames(spec["root"])
    normal = ip.subgame_perfect(tree)["equilibria"][0]["payoffs"]
    for limit in ("support", "plans"):
        if limit == "plans":
            monkeypatch.setattr("interplay.tree.MAX_PLANS", 1)
        for eq in ip.subgame_perfect(tree, max_support_size=2)["equilibria"]:
            full = {**{q: acts[-1] for q, (_, acts) in every.items()}, **flat(eq)}
            assert is_subgame_perfect(spec, parts, full)
            assert eq["payoffs"] == pytest.approx(normal)


@pytest.mark.parametrize("outside, enters", [(-0.05, False), (-0.06, True)])
def test_poker_inside_another_game(outside, enters):
    """A third player and a way out: Ann joins the poker table if -1/18 beats staying home."""
    def third(x):
        if "payoffs" in x:
            return {"payoffs": [*x["payoffs"], 7]}
        if "chance" in x:
            return {"chance": {a: {**b, "then": third(b["then"])} for a, b in x["chance"].items()}}
        return {**x, "actions": {a: third(y) for a, y in x["actions"].items()}}
    tree = ip.load_tree({"players": ["Ann", "Bob", "House"], "root": {"player": "Ann", "actions": {
        "home": {"payoffs": [outside, 3, 0]}, "play": third(lib.kuhn_tree().to_spec()["root"])}}})
    out = ip.subgame_perfect(tree)
    eq, = out["equilibria"]
    assert eq["plan"]["Ann"]["start"] == ("play" if enters else "home")
    assert eq["payoffs"] == pytest.approx({"Ann": -1 / 18, "Bob": 1 / 18, "House": 7} if enters else
                                          {"Ann": outside, "Bob": 3, "House": 0})
    assert eq["plan"]["Bob"]["Q after bet"]["call"] == pytest.approx(1 / 3)       # planned either way
    assert "every equilibrium" in out["notes"][0]


def bank_and_two_guessers(bank, guess=0):
    """The Bank may host two players who choose at the same time; ``bank(match, u)`` is what it gets."""
    def end(match):
        u = guess if match else -guess
        return {"payoffs": [u, -u, bank(match, u)]}
    room = {"player": "Ann", "actions": {a: {"player": "Bob", "info": "Bob", "actions": {b: end(a == b) for b in "xy"}} for a in "xy"}}
    return {"players": ["Ann", "Bob", "Bank"], "root": {"player": "Bank", "actions": {"host": room, "close": {"payoffs": [0, 0, 0.5]}}}}


def test_third_player_who_cares_which_solution_is_played(monkeypatch):
    # Ann and Bob don't care at all, so everything they do is optimal; the Bank wants them to match
    tree = ip.load_tree(bank_and_two_guessers(lambda match, u: int(match)))

    def choices(out):
        return {e["plan"]["Bank"]["start"] for e in out["equilibria"]}
    assert choices(ip.subgame_perfect(tree)) == {"host", "close"}
    monkeypatch.setattr("interplay.tree.MAX_PLANS", 1)
    out = ip.subgame_perfect(tree)
    assert len(choices(out)) == 1                                    # one is missing, and the notes say so
    assert any("Bank moves before it, so equilibria may be missing" in x for x in out["notes"])


@pytest.mark.parametrize("bank", [lambda match, u: 3 * u + 7, lambda match, u: 7])
def test_third_player_tied_to_a_mover(bank, monkeypatch):
    monkeypatch.setattr("interplay.tree.MAX_PLANS", 1)
    out = ip.subgame_perfect(ip.load_tree(bank_and_two_guessers(bank, guess=1)))
    assert out["equilibria"] and not any("Bank" in x for x in out["notes"])


def test_third_player_who_never_moves(monkeypatch):
    monkeypatch.setattr("interplay.tree.MAX_PLANS", 1)
    spec = bank_and_two_guessers(lambda match, u: int(match))
    out = ip.subgame_perfect(ip.load_tree({**spec, "root": spec["root"]["actions"]["host"]}))
    assert any(x.endswith("may give Bank a different payoff") for x in out["notes"])


def test_large_parts_that_are_not_zero_sum_say_so():
    spec = lib.kuhn_tree().to_spec()
    spec["root"]["chance"]["JQ"]["then"]["actions"]["bet"]["actions"]["fold"] = {"payoffs": [1, 1]}
    out = ip.subgame_perfect(ip.load_tree(spec))
    assert out["equilibria"] and "may be missing" in out["notes"][0]


# ------------------------------------------------------- Lemke's algorithm
@pytest.mark.parametrize("n, seed", [(2, s) for s in range(30)] + [(3, s) for s in range(15)])
def test_lemke_on_parts_of_random_trees(n, seed, monkeypatch):
    spec, every = small(700 + seed, n, 4, True, ints=seed % 2 > 0)
    tree, parts = ip.load_tree(spec), subgames(spec["root"])
    for limit in ("support", "plans"):
        if limit == "plans":
            if n == 3:                                    # parts in which all three move need their table
                continue
            monkeypatch.setattr("interplay.tree.MAX_PLANS", 1)
        out = ip.subgame_perfect(tree, max_support_size=2)
        assert out["equilibria"] or any("more than 2 players" in x for x in out["notes"])
        for eq in out["equilibria"]:
            full = {**{q: acts[-1] for q, (_, acts) in every.items()}, **flat(eq)}
            assert is_subgame_perfect(spec, parts, full)


@pytest.mark.parametrize("ints", [True, False])
@pytest.mark.parametrize("depth", [3, 5, 6])
def test_lemke_on_whole_trees(depth, ints):
    rng = np.random.default_rng(depth)
    for _ in range(15):
        tree = ip.load_tree(random_spec(rng, 2, depth, True, ints))
        (value, plan, gap), = _lemke(_Part(tree), starts=1)
        assert gap < 1e-9
        assert list(_describe(tree, plan)["payoffs"].values()) == pytest.approx(value)


@pytest.mark.parametrize("house", [0.05, 0.1, 0.2])
def test_poker_with_a_house_cut(house):
    out = ip.subgame_perfect(lib.kuhn_tree(house))
    assert out["equilibria"]
    for eq in out["equilibria"]:
        # Ann's queen is indifferent to calling: b (2 - 4h) - 2 = -(1 + b).
        # Bob's jack is indifferent to bluffing: -2c + (1 - c)(1 - 2h) = 0
        assert eq["plan"]["Bob"]["J after check"]["bet"] == pytest.approx(1 / (3 - 4 * house))
        assert eq["plan"]["Ann"]["Q after check bet"]["call"] == pytest.approx((1 - 2 * house) / (3 - 2 * house))
        assert sum(eq["payoffs"].values()) < 0
    with pytest.raises(ValueError, match="add up to the same number"):
        ip.solve_zero_sum(lib.kuhn_tree(house))


def test_leduc_with_a_house_cut():
    eq, = ip.subgame_perfect(lib.leduc_tree(house=0.05))["equilibria"]
    assert -0.3 < eq["payoffs"]["Ann"] < eq["payoffs"]["Bob"] < 0


def test_lemke_agrees_with_the_linear_program_when_both_apply():
    for tree in (lib.kuhn_tree(), lib.poker_tree()):
        for value, _, gap in _lemke(_Part(tree)):
            assert gap < 1e-9 and value == pytest.approx(list(ip.solve_zero_sum(tree)["value"].values()))


def test_one_player_deciding_in_the_dark(monkeypatch):
    """Luck is hidden from Ann, and Bob only watches: she picks the better average."""
    monkeypatch.setattr("interplay.tree.MAX_PLANS", 1)
    tree = ip.load_tree({"players": ["Ann", "Bob"], "root": {"chance": {
        w: {"prob": p, "then": {"player": "Ann", "info": "Ann", "actions": {"umbrella": {"payoffs": [2, 1]}, "none": {"payoffs": [u, 0]}}}}
        for w, p, u in (("sun", 0.7, 4), ("rain", 0.3, -5))}}})
    eq, = ip.subgame_perfect(tree)["equilibria"]
    assert eq["plan"]["Ann"] == {"Ann": "umbrella"} and eq["payoffs"] == pytest.approx({"Ann": 2, "Bob": 1})


def as_tree(U):
    """Two players who choose at the same time, written as a tree."""
    return ip.load_tree({"players": ["P0", "P1"], "root": {"player": "P0", "actions": {f"a{i}": {
        "player": "P1", "info": "P1", "actions": {f"b{j}": {"payoffs": [float(x) for x in u]} for j, u in enumerate(row)}}
        for i, row in enumerate(U)}}})


def test_several_starts_find_several_equilibria():
    found = total = 0
    for seed in range(12):
        tree = as_tree(np.random.default_rng(seed).normal(size=(5, 5, 2)))
        every = [e["payoffs"] for e in ip.subgame_perfect(tree)["equilibria"]]           # from the table
        some = _lemke(_Part(tree))
        for value, _, _ in some:
            assert any(value == pytest.approx(list(p.values())) for p in every)
        assert len({tuple(np.round(v, 6)) for v, _, _ in some}) == len(some) <= len(every)          # no doubles
        found, total = found + len(some), total + len(every)
    assert total > found > total / 3 and found > 12


def test_what_nobody_gets_to_see_makes_no_new_equilibrium():
    """A never plays z, so B's answer to z must not double the list."""
    def ask(info, left, right):
        return {"player": "B", "info": info, "actions": {"l": {"payoffs": left}, "r": {"payoffs": right}}}
    tree = ip.load_tree({"players": ["A", "B"], "root": {"player": "A", "actions": {
        "x": ask("x or y", [3, 1], [0, 0]), "y": ask("x or y", [0, 0], [1, 3]), "z": ask("z", [-1, 1], [-1, 1])}}})
    some = _lemke(_Part(tree))
    assert sorted(tuple(np.round(v, 6)) for v, _, _ in some) == [(1, 3), (3, 1)]
    assert len(_lemke(_Part(lib.kuhn_tree(house=0.05)))) == 1


@pytest.mark.parametrize("seed", range(20))
def test_no_two_equilibria_play_out_the_same_way(seed):
    tree = ip.load_tree(random_spec(np.random.default_rng(seed), 2, 4, True, False))
    ends = []
    for _, plan, gap in _lemke(_Part(tree)):
        assert gap < 1e-9
        ends.append({tuple(o["path"]): round(o["prob"], 5) for o in _describe(tree, plan)["outcomes"] if o["prob"] > 1e-5})
    assert ends and all(a != b for a, b in itertools.combinations(ends, 2))


def test_messages_when_there_is_no_result(monkeypatch):
    tree = lib.kuhn_tree(house=0.05)
    monkeypatch.setattr("interplay.sequence.MAX_LEMKE", 10)
    out = ip.subgame_perfect(tree)
    assert out["equilibria"] == [] and "needs 54 rows" in out["notes"][0]
    monkeypatch.undo()
    monkeypatch.setattr("interplay.sequence._pivot", lambda *a: None)
    out = ip.subgame_perfect(tree)
    assert out["equilibria"] == [] and "rounding errors" in out["notes"][0]
    monkeypatch.setattr("interplay.tree.MAX_PLANS", 1)
    with pytest.raises(ValueError, match="rounding errors"):
        ip.subgame_perfect(tree)


def test_long_searches_stop_early(monkeypatch):
    """Four copies of a game with several equilibria below a hidden part: many combinations."""
    U = [[[3, 2], [0, 0]], [[0, 0], [2, 3]]]
    below = as_tree(U).to_spec()["root"]
    copies = iter("ABCD")

    def copy():
        k = next(copies)
        return {**below, "actions": {a: {**x, "info": f"P1 {k}"} for a, x in below["actions"].items()}}
    root = {"player": "P0", "actions": {a: {"player": "P1", "info": "top", "actions": {b: copy() for b in "lr"}} for a in "ud"}}
    tree = ip.load_tree({"players": ["P0", "P1"], "root": root})
    whole = ip.subgame_perfect(tree)["equilibria"]
    monkeypatch.setattr("interplay.tree.MAX_PLANS", 1)
    monkeypatch.setattr("interplay.sequence.MAX_LEMKE", 25)
    out = ip.subgame_perfect(tree)
    assert 0 < len(out["equilibria"]) < len(whole) and any("stopped" in x for x in out["notes"])


def test_the_server_has_a_lower_limit():
    m = pytest.importorskip("interplay.mcp_server")
    assert m.solve_tree(lib.kuhn_tree(house=0.05).to_spec())["equilibria"]
    with pytest.raises(m.ToolError, match="needs 1254 rows .* the limit is 600"):
        m.solve_tree(lib.leduc_tree(house=0.05).to_spec())


# ------------------------------------------------ private traits as a tree
@pytest.mark.parametrize("seed", range(30))
def test_private_traits_written_as_a_tree(seed):
    """Luck picks the types and each player sees only their own: two solvers, one answer."""
    rng = np.random.default_rng(seed)
    g = ip.Game(rng.normal(size=(2, 2, 2)))
    theta, envy = rng.uniform(-1, 1, (2, 2)), rng.uniform(0, 1, (2, 2))
    prior = rng.dirichlet(np.ones(4) * 2).reshape(2, 2)            # correlated
    types = [[{"name": f"t{k}", "theta": theta[i, k], "envy": envy[i, k]} for k in range(2)] for i in range(2)]
    bayes = ip.bayes_nash(ip.unknown_traits(g, types, prior))
    (P, Q), (A, B) = g.players, g.strategies

    def end(k, u):
        return {"payoffs": [float(u[i] + theta[i, k[i]] * u[1 - i] - envy[i, k[i]] * max(u[1 - i] - u[i], 0)) for i in (0, 1)]}
    root = {"chance": {f"{k}{m}": {"prob": float(prior[k, m]), "then": {"player": P, "info": f"{P} t{k}", "actions": {
        a: {"player": Q, "info": f"{Q} t{m}", "actions": {b: end((k, m), g.U[x, y]) for y, b in enumerate(B)}}
        for x, a in enumerate(A)}}} for k in range(2) for m in range(2)}}
    tree = ip.subgame_perfect(ip.load_tree({"players": [P, Q], "root": root}))["equilibria"]

    def numbers(said, acts):
        return [float(said == a) if isinstance(said, str) else said.get(a, 0.0) for a in acts]
    one = sorted(np.round([p for who, acts in ((P, A), (Q, B)) for t in ("t0", "t1")
                           for p in numbers(e["by_type"][who][t]["plays"], acts)], 6).tolist() for e in bayes["pure"] + bayes["mixed"])
    two = sorted(np.round([p for who, acts in ((P, A), (Q, B)) for t in ("t0", "t1")
                           for p in numbers(e["plan"][who][f"{who} {t}"], acts)], 6).tolist() for e in tree)
    assert len(one) == len(two) > 0 and np.allclose(one, two, atol=1e-5)


def test_interfaces(capsys):
    from interplay.__main__ import main
    main(["tree", "kuhn", "--zero-sum"])
    assert json.loads(capsys.readouterr().out)["value"]["Bob"] == pytest.approx(1 / 18)
    with pytest.raises(SystemExit):
        main(["tree", "entry", "--zero-sum"])
    assert "add up to the same number" in capsys.readouterr().err
    m = pytest.importorskip("interplay.mcp_server")
    assert m.solve_zero_sum_tree("leduc")["value"]["Ann"] == pytest.approx(-0.0856, abs=1e-4)
    out = m.solve_tree("leduc")
    assert out["equilibria"][0]["payoffs"]["Ann"] == pytest.approx(-0.0856, abs=1e-4)
    assert "outcomes" not in out["equilibria"][0] and out["empty_threats"] is None
    with pytest.raises(m.ToolError, match="add up to the same number"):
        m.solve_zero_sum_tree("ultimatum")
