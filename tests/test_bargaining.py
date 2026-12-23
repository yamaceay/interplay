import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.__main__ import main
from interplay.game import Game

RULES = ("nash", "kalai_smorodinsky", "egalitarian")


def pay(r):
    return np.array(list(r["payoffs"].values()))


def bimatrix(points):
    """2x2 game whose four outcomes are the given payoff pairs."""
    return Game(np.array(points, float).reshape(2, 2, 2))


# hull frontier: (0,5) - (5,5) - (10,0)
TEXTBOOK = [(0, 0), (10, 0), (0, 5), (5, 5)]


# --------------------------------------------------------- hand-computed answers
@pytest.mark.parametrize("rule, expected", [
    ("nash", (5, 5)), ("egalitarian", (5, 5)), ("kalai_smorodinsky", (20 / 3, 10 / 3))])
def test_textbook_problem(rule, expected):
    r = ip.bargaining_solution(bimatrix(TEXTBOOK), rule, over="hull", disagreement=(0, 0))
    assert pay(r) == pytest.approx(expected, abs=1e-5)
    assert r["pareto_verified"]


@pytest.mark.parametrize("alpha", [0.5, 0.6, 0.75, 0.9, 1.0])
def test_nash_power_splits_a_dollar(alpha):
    g = bimatrix([(0, 0), (1, 0), (0, 1), (0, 0)])
    r = ip.bargaining_solution(g, alpha=alpha, over="hull", disagreement=(0, 0))
    assert pay(r) == pytest.approx((alpha, 1 - alpha), abs=1e-5)
    # with d = (0.2, 0) only the surplus of 0.8 is divided
    r = ip.bargaining_solution(g, alpha=alpha, over="hull", disagreement=(0.2, 0))
    assert pay(r) == pytest.approx((0.2 + 0.8 * alpha, 0.8 * (1 - alpha)), abs=1e-5)


def test_chicken():
    g = lib.chicken()
    for rule in RULES:
        assert pay(ip.bargaining_solution(g, rule)) == pytest.approx((5.25, 5.25), abs=1e-5)
        assert pay(ip.bargaining_solution(g, rule, over="hull")) == pytest.approx((6, 6), abs=1e-5)
    assert pay(ip.bargaining_solution(g, alpha=0.9, over="hull")) == pytest.approx((6.5, 4), abs=1e-5)


# ------------------------------------------------------------------- axioms
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("rule", ["nash", "kalai_smorodinsky"])
def test_rescaling_payoffs_changes_nothing(seed, rule):
    g = Game.random((3, 3), seed=seed, integer=False)
    s, t = np.array([7.0, 0.3]), np.array([-4.0, 11.0])
    a = pay(ip.bargaining_solution(g, rule, 0.35, over="hull"))
    b = pay(ip.bargaining_solution(Game(g.U * s + t), rule, 0.35, over="hull"))
    assert b == pytest.approx(a * s + t, abs=1e-4)


def test_independence_of_irrelevant_alternatives():
    # lowering player 1's unchosen best outcome moves KS but not Nash
    small = bimatrix([(0, 0), (7, 3), (0, 5), (5, 5)])
    big = bimatrix(TEXTBOOK)
    kw = dict(over="hull", disagreement=(0, 0))
    assert pay(ip.bargaining_solution(small, "nash", **kw)) == pytest.approx(
        pay(ip.bargaining_solution(big, "nash", **kw)), abs=1e-5)
    assert abs(pay(ip.bargaining_solution(small, "kalai_smorodinsky", **kw))
               - pay(ip.bargaining_solution(big, "kalai_smorodinsky", **kw))).max() > 0.1


# ------------------------------------------------------ properties, random games
@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("over", ["CE", "CCE", "hull"])
@pytest.mark.parametrize("rule", RULES)
def test_monotone_rational_and_pareto(seed, over, rule):
    g = Game.random((3, 3), seed=400 + seed, integer=False)
    prev = -np.inf
    for alpha in (0, 0.2, 0.5, 0.8, 1):
        r = ip.bargaining_solution(g, rule, alpha, over=over)
        assert r["pareto_verified"] and r.get("optimality_gap", 0) < 1e-6
        assert min(r["gains"].values()) > -1e-5
        assert sum(r["distribution"].values()) == pytest.approx(1)
        assert pay(r)[0] >= prev - 1e-5
        prev = pay(r)[0]
        mu = np.zeros(g.shape)
        for k, p in r["distribution"].items():
            mu[tuple(g.strategies[i].index(s) for i, s in enumerate(k.split(" , ")))] = p
        assert g.joint_expected(mu) == pytest.approx(pay(r), abs=1e-8)
        if over != "hull":
            assert ip.joint_gaps(g, mu)[f"{over.lower()}_gap"] < 1e-6


@pytest.mark.parametrize("seed", range(10))
def test_nash_beats_a_dense_scan_of_the_frontier(seed):
    g = Game.random((3, 3), seed=500 + seed, integer=False)
    for alpha in (0.1, 0.5, 0.7):
        r = ip.bargaining_solution(g, alpha=alpha)
        d = np.array(list(r["disagreement"].values()))
        w = np.array([alpha, 1 - alpha])
        V = np.array([pay(p) for p in ip.pareto_frontier(g)])
        t = np.linspace(0, 1, 2001)[:, None]
        scan = np.vstack([V] + [a * (1 - t) + b * t for a, b in zip(V, V[1:])])

        def product(u):          # LP round-off is not a gain: (1e-8) ** 0.1 is 0.16
            gain = np.where(u - d > 1e-6, u - d, 0)
            return np.prod(gain ** w, axis=-1)

        value, got = product(scan), product(pay(r))
        assert got >= value.max() - 1e-6
        if value.max() > 1e-3:
            assert pay(r) == pytest.approx(scan[value.argmax()], abs=0.02 * np.ptp(g.U))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("rule", RULES)
def test_three_players(seed, rule):
    g = Game.random((2, 3, 2), seed=600 + seed, integer=False)
    for over in ("CE", "hull"):
        for w in ([1, 1, 1], [3, 1, 0], [0, 0, 1]):
            r = ip.bargaining_solution(g, rule, weights=w, over=over)
            assert r["pareto_verified"] and "alpha" not in r
            assert min(r["gains"].values()) > -1e-5
            assert r.get("optimality_gap", 0) < 1e-6
        assert r["payoffs"]["P3"] == pytest.approx(r["ideal"]["P3"], abs=1e-5)


@pytest.mark.parametrize("shape, seed, integer, weights", [
    ((5, 5), 1022, False, [7.73e-7, 1]), ((2, 2, 2), 688, False, [3.49e-6, 0.4, 0.6])])
def test_nash_is_exact_for_tiny_weights(shape, seed, integer, weights):
    g = Game.random(shape, seed=seed, integer=integer)
    r = ip.bargaining_solution(g, weights=weights, over="hull")
    assert r["optimality_gap"] < 1e-6 and r["pareto_verified"]


# ------------------------------------------------------------- degenerate cases
@pytest.mark.parametrize("rule", RULES)
def test_nothing_to_bargain_over(rule):
    for g in (lib.matching_pennies(), lib.rock_paper_scissors(), Game(np.ones((2, 2, 2)))):
        for over in ("CE", "hull"):
            r = ip.bargaining_solution(g, rule, over=over)
            assert list(r["gains"].values()) == pytest.approx([0, 0], abs=1e-5)


@pytest.mark.parametrize("rule", RULES)
def test_player_who_cannot_gain_does_not_block_the_other(rule):
    g = bimatrix([(0, 1), (4, 1), (0, 1), (2, 1)])
    r = ip.bargaining_solution(g, rule, over="hull", disagreement=(0, 1))
    assert pay(r) == pytest.approx((4, 1), abs=1e-5)


@pytest.mark.parametrize("kw", [
    dict(rule="nope"), dict(over="nash"), dict(alpha=2), dict(players=(1, 1)), dict(weights=[1]),
    dict(disagreement=[0]), dict(disagreement=[0, float("nan")]), dict(disagreement=[7, 7])])
def test_bad_arguments(kw):
    with pytest.raises(ValueError):
        ip.bargaining_solution(lib.chicken(), **kw)


def test_cli(tmp_path, capsys):
    f = tmp_path / "g.json"
    f.write_text(json.dumps({"payoffs": lib.chicken().U.tolist()}))
    main(["bargain", str(f), "--over", "hull", "--alpha", "0.9"])
    assert pay(json.loads(capsys.readouterr().out)) == pytest.approx((6.5, 4), abs=1e-5)
    with pytest.raises(SystemExit):
        main(["bargain", str(f), "--disagreement", "99", "99"])
