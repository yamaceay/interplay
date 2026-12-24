import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.__main__ import main
from interplay.bayesian import BayesianGame
from interplay.game import Game

C, D = "Cooperate", "Defect"


def fair_or_selfish(q=0.5):
    """Prisoner's Dilemma: generous unless exploited (theta 0.8), or selfish."""
    return [[{"name": "fair", "theta": 0.8, "prob": q, "rules": [{"when": {other: D}, "theta": 0}]},
             {"name": "selfish", "theta": 0, "prob": 1 - q}] for other in ("Col", "Row")]


def plans(eq):
    return [{t: next(iter(r["plays"])) for t, r in rows.items()} for rows in eq["by_type"].values()]


def random_bayesian(shape, types, seed, correlated=True):
    rng = np.random.default_rng(seed)
    n = len(shape)
    prior = rng.dirichlet(np.ones(int(np.prod(types)))).reshape(types)
    if not correlated:
        prior = np.array(1.0)
        for t in types:
            prior = np.multiply.outer(prior, rng.dirichlet(np.ones(t)))
    return BayesianGame(rng.uniform(-5, 5, (*types, *shape, n)), prior, [f"P{i}" for i in range(n)],
                        [[f"t{k}" for k in range(t)] for t in types],
                        [[f"a{k}" for k in range(m)] for m in shape])


# --------------------------------------------------------- hand-computed answers
def test_trust_needs_five_sevenths():
    # fair type: cooperating gives 5.4q, defecting 5q + (1 - q), so cooperate iff q >= 5/7
    out = ip.belief_sweep(ip.unknown_traits(lib.prisoners_dilemma(), fair_or_selfish()), "fair")
    assert out["thresholds"] == pytest.approx([5 / 7])
    never = {p: {"fair": D, "selfish": D} for p in ("Row", "Col")}
    trust = {p: {"fair": C, "selfish": D} for p in ("Row", "Col")}
    assert out["segments"][0]["pure"] == [never]
    assert sorted(map(str, out["segments"][1]["pure"])) == sorted(map(str, [never, trust]))


def test_equilibrium_payoffs_by_type():
    out = ip.bayes_nash(ip.unknown_traits(lib.prisoners_dilemma(), fair_or_selfish(0.9)))
    trust = next(e for e in out["pure"] if plans(e)[0]["fair"] == C)
    fair, selfish = trust["by_type"]["Row"]["fair"], trust["by_type"]["Row"]["selfish"]
    assert fair["payoff"] == pytest.approx(0.9 * 3) and fair["adjusted_payoff"] == pytest.approx(0.9 * 5.4)
    assert selfish["payoff"] == selfish["adjusted_payoff"] == pytest.approx(0.9 * 5 + 0.1)
    assert trust["payoffs"]["Row"] == pytest.approx(0.9 * 2.7 + 0.1 * 4.6)
    # the mixed equilibrium makes the fair type indifferent: P(other cooperates) = 5/7
    mixed, = out["mixed"]
    assert 0.9 * mixed["by_type"]["Col"]["fair"]["plays"][C] == pytest.approx(5 / 7)
    assert mixed["gap"] < 1e-8


def test_correlated_types_carry_information():
    # half the pairs are fair, half selfish. If types match, a fair player knows the other is fair.
    t, pd = fair_or_selfish(), lib.prisoners_dilemma()
    assert len(ip.bayes_nash(ip.unknown_traits(pd, t))["pure"]) == 1
    matched = ip.bayes_nash(ip.unknown_traits(pd, t, prior=[[0.5, 0], [0, 0.5]]))
    assert {plans(e)[0]["fair"] for e in matched["pure"]} == {C, D}


# ------------------------------------------------------------------ consistency
@pytest.mark.parametrize("name", ["prisoners_dilemma", "chicken", "battle_of_sexes", "matching_pennies", "stag_hunt"])
def test_one_type_is_the_ordinary_trait_game(name):
    g = lib.ALL[name]()
    known = ip.trait_equilibria(g, 0.3)
    out = ip.bayes_nash(ip.unknown_traits(g, [{"name": "x", "theta": 0.3}]))
    assert [[r["x"] for r in plans(e)] for e in out["pure"]] == [e["profile"] for e in known["pure_nash"]]
    assert len(out["mixed"]) == len(known["mixed_nash"])
    for e, k in zip(out["pure"], known["pure_nash"]):
        assert e["payoffs"] == pytest.approx(k["payoffs"])
        assert e["adjusted_payoffs"] == pytest.approx(k["adjusted_payoffs"])


@pytest.mark.parametrize("shape, types", [((2, 2), (2, 2)), ((3, 2), (2, 3)), ((2, 2, 2), (2, 1, 2))])
@pytest.mark.parametrize("seed", range(6))
def test_pure_matches_harsanyi_normal_form(shape, types, seed):
    bg = random_bayesian(shape, types, seed)
    nf = ip.normal_form(bg)
    got = []
    for e in ip.bayes_nash(bg)["pure"]:
        assert e["gap"] < 1e-8
        got.append(tuple("; ".join(f"{t}: {a}" for t, a in p.items()) for p in plans(e)))
    assert sorted(got) == sorted(nf.profile_label(p) for p in ip.pure_nash(nf))


@pytest.mark.parametrize("seed", range(8))
def test_mixed_equilibria_exist_and_are_exact(seed):
    bg = random_bayesian((2, 2), (2, 2), 50 + seed)
    out = ip.bayes_nash(bg)
    assert len(out["pure"]) + len(out["mixed"]) >= 1            # Nash's theorem
    assert (len(out["pure"]) + len(out["mixed"])) % 2 == 1      # generic games have an odd number
    nf = ip.normal_form(bg)
    for e in out["mixed"]:
        assert e["gap"] < 1e-7
        # independent check: turn each type's mix into a mix over plans in the normal form
        sigma = []
        for i, rows in enumerate(e["by_type"].values()):
            x = np.array(1.0)
            for r in rows.values():
                x = np.multiply.outer(x, [r["plays"].get(a, 0) for a in bg.strategies[i]])
            sigma.append(x.ravel())
        assert ip.nash_gap(nf, sigma) < 1e-7
        assert nf.expected_payoffs(sigma) == pytest.approx(list(e["adjusted_payoffs"].values()))


@pytest.mark.parametrize("shape, types, vary", [((2, 2), (2, 2), None), ((2, 3), (3, 2), None),
                                                ((3, 2), (2, 2), [1]), ((2, 2, 2), (2, 2, 2), [0])])
@pytest.mark.parametrize("seed", range(5))
def test_belief_sweep_matches_brute_force(shape, types, vary, seed):
    bg = random_bayesian(shape, types, 90 + seed, correlated=False)
    out = ip.belief_sweep(bg, "t0", vary)
    segs = out["segments"]
    assert segs[0]["from"] == 0 and segs[-1]["to"] == 1
    for s in segs:
        for f in (0.01, 0.5, 0.99):
            q = s["from"] + f * (s["to"] - s["from"])
            prior = np.array(1.0)
            for i in range(bg.n):
                m = bg.marginal(i)
                if vary is None or i in vary:
                    m = np.r_[q, m[1:] * (1 - q) / m[1:].sum()]
                prior = np.multiply.outer(prior, m)
            at_q = BayesianGame(bg.U, prior, bg.players, bg.types, bg.strategies)
            nf = ip.normal_form(at_q)
            got = [tuple("; ".join(f"{t}: {a}" for t, a in p.items()) for p in e.values()) for e in s["pure"]]
            assert sorted(got) == sorted(nf.profile_label(p) for p in ip.pure_nash(nf))


def test_private_theta_per_player_and_rules():
    g = Game.random((2, 2, 2), seed=1)
    ts = [[{"name": "x", "theta": [9, 0.5, -1], "rules": [{"toward": 2, "when": {1: 0}, "theta": 0}]}],
          [{"name": "y", "theta": 0}], [{"name": "z", "theta": 1}]]
    U = ip.unknown_traits(g, ts).U[0, 0, 0]
    T = [[0, 0.5, -1], [0, 0, 0], [1, 1, 0]]
    assert np.allclose(U, ip.with_traits(g, T, [{"player": 0, "toward": 2, "when": {1: 0}, "theta": 0}]).U)


def test_notes_and_limits():
    three = ip.unknown_traits(lib.three_player_public_goods(), [{"name": "a", "theta": 0}, {"name": "b", "theta": 1}])
    assert "2 players" in ip.bayes_nash(three)["mixed_note"]
    with pytest.raises(ValueError, match="one player"):
        ip.belief_sweep(three, "a")
    with pytest.raises(ValueError, match="too many pure plans"):
        ip.bayes_nash(ip.unknown_traits(lib.travelers_dilemma(), [{"name": str(k), "theta": k} for k in range(3)]))
    with pytest.raises(ValueError, match="too many type combinations"):
        ip.unknown_traits(Game(np.zeros((4,) * 6 + (6,))), [{"name": str(k), "theta": k} for k in range(6)])
    with pytest.raises(ValueError, match="correlated"):
        ip.belief_sweep(ip.unknown_traits(lib.prisoners_dilemma(), fair_or_selfish(), [[0.5, 0], [0, 0.5]]), "fair")


# -------------------------------------------------------------------- errors
@pytest.mark.parametrize("types, msg", [
    ([], "non-empty"), ("x", "non-empty"), ([[{"name": "a", "theta": 0}]], "per player"),
    ([{"name": "a"}], "needs"), ([{"name": "a", "theta": 0, "x": 1}], "needs"),
    ([{"name": "a", "theta": [1]}], "theta"), ([{"name": "a", "theta": "z"}], "theta"),
    ([{"name": "a", "theta": float("nan")}], "theta"),
    ([{"name": "a", "theta": 0}, {"name": "a", "theta": 1}], "unique"),
    ([{"name": "a", "theta": 0, "prob": 1}, {"name": "b", "theta": 1}], "every type"),
    ([{"name": "a", "theta": 0, "prob": 1}, {"name": "b", "theta": 1, "prob": 0}], "remove it"),
    ([{"name": "a", "theta": 0, "prob": 2}, {"name": "b", "theta": 1, "prob": -1}], "non-negative"),
    ([{"name": "a", "theta": 0, "rules": [{"player": 0, "theta": 1}]}], "without 'player'")])
def test_bad_types(types, msg):
    with pytest.raises(ValueError, match=msg):
        ip.unknown_traits(lib.chicken(), types)


@pytest.mark.parametrize("kw", [dict(low=0.5, high=0.5), dict(high=1.1), dict(vary=["Zed"]), dict(vary=[]),
                                dict(type_name="nope"), dict(type_name="nope", vary=[0])])
def test_bad_sweep(kw):
    bg = ip.unknown_traits(lib.prisoners_dilemma(), fair_or_selfish())
    with pytest.raises(ValueError):
        ip.belief_sweep(bg, **{"type_name": "fair", **kw})


def test_cli(tmp_path, capsys):
    f = tmp_path / "g.json"
    f.write_text(json.dumps(ip.game_to_spec(lib.prisoners_dilemma())))
    types = json.dumps(fair_or_selfish(0.9))
    main(["beliefs", str(f), "--types", types, "--sweep", "fair"])
    assert json.loads(capsys.readouterr().out)["thresholds"] == pytest.approx([5 / 7])
    main(["beliefs", str(f), "--types", types])
    assert len(json.loads(capsys.readouterr().out)["pure"]) == 2
    with pytest.raises(SystemExit):
        main(["beliefs", str(f), "--types", "[]"])
