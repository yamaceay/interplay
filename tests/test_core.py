import json
import os

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.game import Game

ROOT = os.path.dirname(os.path.dirname(__file__))


# --------------------------------------------------------------- representation
def test_legacy_json_loads():
    g = Game.load(os.path.join(ROOT, "examples", "legacy_4x4.json"))
    assert g.shape == (4, 4) and ip.equilibria.is_constant_sum(g)


def test_restrict_keeps_original_labels():
    g = lib.travelers_dilemma()
    sub = g.restrict([[0, 3, 5], [1, 2]])
    assert sub.strategies[0] == ["2", "5", "7"]
    assert list(sub.survivors[0]) == [0, 3, 5]
    assert sub.restrict([[1, 2], [0]]).strategies[0] == ["5", "7"]


def test_expected_payoffs_match_bruteforce():
    g = Game.random((2, 3, 2), seed=3, integer=False)
    rng = np.random.default_rng(0)
    sig = [rng.dirichlet(np.ones(m)) for m in g.shape]
    brute = sum(sig[0][a] * sig[1][b] * sig[2][c] * g.U[a, b, c] for a, b, c in np.ndindex(*g.shape))
    assert np.allclose(g.expected_payoffs(sig), brute)
    for i in range(3):
        dev = g.deviation_payoffs(i, sig)
        for s in range(g.shape[i]):
            e = np.zeros(g.shape[i]); e[s] = 1
            s2 = list(sig); s2[i] = e
            assert np.isclose(dev[s], g.expected_payoffs(s2)[i])


# ---------------------------------------------------------------- dominance
def test_pd_solved_by_pure_strict():
    r = ip.iterated_elimination(lib.prisoners_dilemma(), "strict", "pure")
    assert r.solved and r.survivors == {"Row": ["Defect"], "Col": ["Defect"]}


def test_mixed_dominance_beyond_original():
    g = lib.mixed_dominance_example()
    assert ip.check_dominated(g, 0, 1, "strict", "pure") is None
    c = ip.check_dominated(g, 0, 1, "strict", "mixed")
    assert c is not None and c.margin == pytest.approx(0.5)
    assert c.mixture == pytest.approx({"Top": 0.5, "Bottom": 0.5})


@pytest.mark.parametrize("seed", range(25))
def test_pearce_duality(seed):
    """dominance margin == - best-response slack (LP duality), 2 and 3 players."""
    shape = [(3, 3), (4, 2), (2, 2, 3)][seed % 3]
    g = Game.random(shape, seed=seed, integer=False)
    for i in range(g.n):
        for a in range(g.shape[i]):
            m = ip.dominance_margin(g, i, a)
            w = ip.best_response_witness(g, i, a)
            assert m == pytest.approx(-w.slack, abs=1e-7)
            assert (ip.check_dominated(g, i, a, "strict", "mixed") is not None) == (m > 1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_strict_elimination_is_order_independent(seed):
    g = Game.random([(4, 4), (3, 3, 2)][seed % 2], low=-4, high=5, seed=seed)
    ref = ip.iterated_elimination(g, "strict", "mixed")
    eg = ip.elimination_graph(g, "strict", "mixed")
    assert len(eg.terminals) == 1
    assert eg.state_game(eg.terminals[0]).strategies == ref.game.strategies


def test_weak_elimination_order_dependence():
    eg = ip.elimination_graph(lib.weak_order_dependence(), "weak", "pure")
    s = eg.summary()
    assert s["order_dependent"] and s["n_terminals"] == 3
    payoffs = {tuple(eg.state_game(t).U.reshape(-1, 2)[0]) for t in eg.terminals}
    assert (2.0, 1.0) in payoffs and (1.0, 1.0) in payoffs


def test_legacy_game_reproduces_st_py_branches_correctly():
    eg = ip.elimination_graph(lib.legacy_payoff(), "weak", "pure", step="player")
    terms = [eg.state_game(t).strategies for t in eg.terminals]
    assert [["s3"], ["s0", "s3"]] in terms and [["s0", "s3"], ["s3"]] in terms


def test_dominance_solvable_classics():
    assert ip.iterated_elimination(lib.travelers_dilemma(), "strict", "mixed").survivors == \
        {"P1": ["2"], "P2": ["2"]}
    c = ip.iterated_elimination(lib.cournot(), "strict", "mixed")
    # integer best responses tie at odd residuals, so discrete Cournot stops at {3,4,5}
    assert c.survivors == {"Firm1": ["3", "4", "5"], "Firm2": ["3", "4", "5"]}
    b = ip.iterated_elimination(lib.guess_two_thirds(), "weak", "mixed")
    assert b.survivors == {"P1": ["0"], "P2": ["0"]}
    pg = ip.iterated_elimination(lib.three_player_public_goods(), "strict", "pure")
    assert pg.solved and pg.game.strategies == [["Keep"]] * 3


def test_pure_dominance_is_ordinal():
    g = Game.random((4, 4), seed=7)
    a = ip.iterated_elimination(g, "strict", "pure").game.strategies
    b = ip.iterated_elimination(g.ordinalize(), "strict", "pure").game.strategies
    assert a == b


# --------------------------------------------------------------- robustness
def test_robust_dominance_and_elicitation():
    g = lib.mixed_dominance_example()
    lo, hi = g.U.copy(), g.U.copy()
    lo[1, 0, 0], hi[1, 0, 0] = 0.0, 2.0         # P1's Middle-vs-Left payoff uncertain
    gi = Game(g.U, g.players, g.strategies, U_low=lo, U_high=hi)
    rv = ip.robust_vs_nominal(gi)
    assert "Middle" not in rv["nominal_survivors"]["P1"]
    assert "Middle" in rv["robust_survivors"]["P1"]
    t = ip.elicitation_targets(gi)
    assert t and any(c["own"] == "Middle" and c["vs"] == {"P2": "Left"} for c in t[0]["cells"])
    assert ip.questions(t)


# ---------------------------------------------------------------- equilibria
def test_pure_and_mixed_nash():
    assert ip.equilibria.pure_nash_labels(lib.battle_of_sexes()) == \
        [("Opera", "Opera"), ("Football", "Football")]
    eqs = ip.support_enumeration(lib.battle_of_sexes())
    assert len(eqs) == 3
    (x, y), = ip.support_enumeration(lib.rock_paper_scissors())
    assert np.allclose(x, 1 / 3) and np.allclose(y, 1 / 3)


def test_ce_beats_nash_in_chicken():
    mu, v = ip.correlated_equilibrium(lib.chicken(), "CE", "welfare")
    assert v.sum() == pytest.approx(10.5)
    assert ip.joint_gaps(lib.chicken(), mu)["ce_gap"] < 1e-8


def test_cce_contains_ce():
    g = Game.random((3, 3), seed=11, integer=False)
    _, v_ce = ip.correlated_equilibrium(g, "CE")
    _, v_cce = ip.correlated_equilibrium(g, "CCE")
    assert v_cce.sum() >= v_ce.sum() - 1e-8


def test_maxmin_equals_value_in_zero_sum():
    g = lib.rock_paper_scissors()
    x, v = ip.maxmin(g, 0)
    assert v == pytest.approx(0) and np.allclose(x, 1 / 3)


def test_stackelberg_commitment_value():
    g = Game.from_bimatrix([[2, 4], [1, 3]], [[1, 0], [0, 1]])
    s = ip.stackelberg(g, 0)
    assert s["leader_value"] == pytest.approx(3.5)


# ----------------------------------------------------------------- dynamics
def test_regret_matching_reaches_cce_and_ce():
    for g in (lib.chicken(), lib.rock_paper_scissors(), lib.three_player_public_goods()):
        ext = ip.regret_matching(g, 4000)
        assert ip.joint_gaps(g, ext.joint)["cce_gap"] < 0.05
        sw = ip.regret_matching(g, 4000, swap=True)
        assert ip.joint_gaps(g, sw.joint)["ce_gap"] < 0.05


def test_replicator_kills_dominated():
    r = ip.replicator(lib.prisoners_dilemma(), 3000, step=0.1)
    assert r.last[0][0] < 1e-3 and r.last[1][0] < 1e-3


def test_qre_limits():
    mp = ip.logit_qre(lib.matching_pennies(), 5.0)
    assert np.allclose(mp[0], 0.5, atol=1e-6)
    path = ip.qre_path(lib.prisoners_dilemma())
    assert path[-1][1][0][1] > 0.99


def test_fictitious_play_zero_sum():
    r = ip.fictitious_play(lib.rock_paper_scissors(), 20000)
    assert ip.nash_gap(lib.rock_paper_scissors(), r.average) < 0.02


# --------------------------------------------------------------- end to end
def test_analyze_runs_and_serialises():
    from interplay.output import plain
    for name, f in lib.ALL.items():
        g = f()
        rep = ip.analyze(g)
        json.dumps(plain(rep))
        assert ip.to_markdown(rep)


def test_example_spec_end_to_end():
    spec = json.load(open(os.path.join(ROOT, "examples", "price_war_spec.json")))
    g, ordinal = ip.load_game(spec)
    assert not ordinal and g.has_intervals
    rep = ip.analyze(g)
    assert rep["robust"]["robust_survivors"]["Café A"] == ["Match", "Discount"]
    assert len(rep["robust"]["questions"]) == 1 and "below 3" in rep["robust"]["questions"][0]


def test_version_is_the_one_in_the_changelog(capsys):
    from interplay.__main__ import main
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0 and capsys.readouterr().out.strip() == f"interplay {ip.__version__}"
    with open(os.path.join(ROOT, "CHANGELOG.md"), encoding="utf-8") as f:
        latest = next(line for line in f if line.startswith("## ") and "Unreleased" not in line)
    assert latest.split()[1] == ip.__version__
