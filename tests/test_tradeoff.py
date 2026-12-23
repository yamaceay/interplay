import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.game import Game
from interplay.tradeoff import _Polytope

ALPHAS = np.linspace(0, 1, 11)


def _pay(r, game, i):
    return r["payoffs"][game.players[i]]


def _dominated_by_any(v, V, tol=1e-6):
    return bool(np.any(np.all(V >= v - tol, axis=1) & np.any(V > v + tol, axis=1)))


# ---------------------------------------------------------------- chicken
def test_chicken_ce_endpoints_and_balance():
    g = lib.chicken()
    lo = ip.pareto_tradeoff(g, 0.0)
    hi = ip.pareto_tradeoff(g, 1.0)
    mid = ip.pareto_tradeoff(g, 0.5)
    assert (_pay(lo, g, 0), _pay(lo, g, 1)) == pytest.approx((2, 7))
    assert (_pay(hi, g, 0), _pay(hi, g, 1)) == pytest.approx((7, 2))
    assert (_pay(mid, g, 0), _pay(mid, g, 1)) == pytest.approx((5.25, 5.25))
    assert mid["pareto_verified"] and sum(mid["distribution"].values()) == pytest.approx(1)


def test_chicken_frontiers():
    g = lib.chicken()
    ce = [v for p in ip.pareto_frontier(g, over="CE") for v in p["payoffs"].values()]
    assert ce == pytest.approx([2, 7, 5.25, 5.25, 7, 2])
    pure = [v for p in ip.pareto_frontier(g, over="pure") for v in p["payoffs"].values()]
    assert pure == pytest.approx([2, 7, 6, 6, 7, 2])
    nash = ip.pareto_frontier(g, over="nash")
    assert len(nash) == 3 and "mixed" in nash[1]


def test_swapping_players_mirrors_alpha():
    g = lib.chicken()
    for a in ALPHAS:
        r1 = ip.pareto_tradeoff(g, a, (0, 1))
        r2 = ip.pareto_tradeoff(g, 1 - a, (1, 0))
        assert _pay(r1, g, 0) == pytest.approx(_pay(r2, g, 0), abs=1e-6)


# -------------------------------------------------------- properties, random games
@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("over", ["CE", "CCE", "pure", "nash"])
def test_monotone_and_pareto(seed, over):
    g = Game.random((3, 3), seed=seed, integer=False)
    prev = -np.inf
    for a in ALPHAS:
        r = ip.pareto_tradeoff(g, a, over=over)
        ua = _pay(r, g, 0)
        assert ua >= prev - 1e-6, f"player a's payoff fell when alpha rose to {a}"
        prev = ua
        assert r["pareto_verified"]
    if over in ("pure", "nash"):
        # check against brute force over all candidates
        from interplay.tradeoff import _candidates
        V, _ = _candidates(g, over)
        r = ip.pareto_tradeoff(g, 0.3, over=over)
        assert not _dominated_by_any(np.array(list(r["payoffs"].values())), V)


@pytest.mark.parametrize("seed", range(8))
def test_ce_extremes_match_lp_optimum(seed):
    g = Game.random((3, 2), seed=100 + seed, integer=False)
    for i, alpha in ((0, 1.0), (1, 0.0)):
        w = np.zeros(2); w[i] = 1
        _, v = ip.correlated_equilibrium(g, "CE", w)
        r = ip.pareto_tradeoff(g, alpha)
        assert _pay(r, g, i) == pytest.approx(v[i], abs=1e-6)


@pytest.mark.parametrize("seed", range(8))
def test_ce_result_is_a_ce(seed):
    g = Game.random((3, 3), seed=200 + seed, integer=False)
    r = ip.pareto_tradeoff(g, 0.37)
    mu = np.zeros(g.shape)
    for k, p in r["distribution"].items():
        prof = tuple(g.strategies[i].index(s) for i, s in enumerate(k.split(" , ")))
        mu[prof] = p
    assert ip.joint_gaps(g, mu)["ce_gap"] < 1e-6


@pytest.mark.parametrize("seed", range(6))
def test_ce_frontier_vertices_are_pareto_and_sorted(seed):
    g = Game.random((3, 3), seed=300 + seed, integer=False)
    pts = ip.pareto_frontier(g, over="CE")
    P = _Polytope(g, "CE")
    xs = [p["payoffs"]["P1"] for p in pts]
    ys = [p["payoffs"]["P2"] for p in pts]
    assert xs == sorted(xs) and ys == sorted(ys, reverse=True)
    for p in pts:
        assert P.pareto_gap(np.array([p["payoffs"]["P1"], p["payoffs"]["P2"]])) < 1e-5
    # every tradeoff point lies on the frontier: no frontier vertex dominates it
    V = np.array([[x, y] for x, y in zip(xs, ys)])
    for a in ALPHAS:
        r = ip.pareto_tradeoff(g, a)
        assert not _dominated_by_any(np.array([_pay(r, g, 0), _pay(r, g, 1)]), V)


# --------------------------------------------------------------- n players
def test_three_player_weights():
    g = Game.random((2, 2, 2), seed=5, integer=False)
    for over in ("CE", "pure"):
        for w in ([1, 0, 0], [0, 0, 1], [1, 1, 1]):
            r = ip.pareto_tradeoff(g, weights=w, over=over)
            assert r["pareto_verified"] and "alpha" not in r
        best = ip.pareto_tradeoff(g, weights=[0, 0, 1], over=over)
        assert best["payoffs"]["P3"] == pytest.approx(best["ideal"]["P3"], abs=1e-6)


def test_players_argument_in_three_player_game():
    g = lib.three_player_public_goods()
    r = ip.pareto_tradeoff(g, 1.0, players=(2, 0), over="pure")
    assert r["favours"] == "P3"


# ------------------------------------------------------------------ errors
@pytest.mark.parametrize("kw", [
    dict(alpha=1.5), dict(alpha=-0.1), dict(players=(0, 0)), dict(players=(0, 5)),
    dict(over="nope"), dict(weights=[1]), dict(weights=[-1, 2]), dict(weights=[0, 0]),
])
def test_bad_arguments(kw):
    with pytest.raises(ValueError):
        ip.pareto_tradeoff(lib.chicken(), **kw)


def test_no_pure_nash_uses_mixed_or_raises():
    mp = lib.matching_pennies()
    r = ip.pareto_tradeoff(mp, 0.5, over="nash")        # mixed equilibrium only
    assert "mixed" in r
    g3 = Game(np.array([[[[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [1, 0, 0]]],
                        [[[0, 0, 1], [0, 0, 1]], [[0, 0, 1], [0, 0, 1]]]], float))
    if not ip.pure_nash(g3):
        with pytest.raises(ValueError, match="no outcomes"):
            ip.pareto_tradeoff(g3, 0.5, over="nash")


def test_degenerate_constant_game():
    g = Game(np.ones((2, 2, 2)))
    for over in ("CE", "pure", "nash"):
        r = ip.pareto_tradeoff(g, 0.2, over=over)
        assert r["payoffs"] == {"P1": 1.0, "P2": 1.0}
    assert len(ip.pareto_frontier(g)) == 1
