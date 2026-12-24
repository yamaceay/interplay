"""Envy and guilt (inequality aversion), checked against the published formula written out in loops."""
import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.__main__ import main
from interplay.game import Game

# random guilt can be 1 or more, which is allowed but gives a warning
LOUD = pytest.mark.filterwarnings("ignore:guilt of 1 or more:UserWarning")
PD = lib.prisoners_dilemma()                    # payoffs 5, 3, 1, 0
C, D = "Cooperate", "Defect"


def formula(u, theta, envy, guilt):
    n = len(u)
    return [u[i] + sum(theta[i][j] * u[j] - envy[i] / (n - 1) * max(u[j] - u[i], 0) - guilt[i] / (n - 1) * max(u[i] - u[j], 0)
                       for j in range(n) if j != i) for i in range(n)]


def random_traits(rng, n):
    return rng.uniform(-1, 1, (n, n)), rng.uniform(-0.5, 2, n), rng.uniform(-0.5, 1.5, n)


@LOUD
@pytest.mark.parametrize("shape, seed", [((2, 3), 0), ((3, 3), 1), ((2, 2, 2), 2), ((2, 2, 3, 2), 3)])
def test_formula(shape, seed):
    rng = np.random.default_rng(seed)
    game = Game(rng.normal(size=(*shape, len(shape))))
    theta, envy, guilt = random_traits(rng, game.n)
    felt = ip.with_traits(game, theta, envy=envy, guilt=guilt)
    for p in np.ndindex(*shape):
        assert felt.U[p] == pytest.approx(formula(game.U[p], theta, envy, guilt))


def test_nothing_changes_without_envy_and_guilt():
    assert np.array_equal(ip.with_traits(PD, 0.3).U, ip.with_traits(PD, 0.3, envy=0, guilt=[0, 0]).U)
    assert ip.trait_sweep(PD)["low"] == -1 and ip.trait_sweep(PD, what="envy")["low"] == 0


@LOUD
@pytest.mark.parametrize("seed", range(12))
def test_interval_bounds_are_exact(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 2
    low = rng.uniform(-2, 2, (1,) * n + (n,))
    high = low + rng.uniform(0, 2, low.shape)
    theta, envy, guilt = random_traits(rng, n)
    felt = ip.with_traits(Game((low + high) / 2, U_low=low, U_high=high), theta, envy=envy, guilt=guilt)
    lo, hi = felt.U_low.ravel(), felt.U_high.ravel()
    # every kink lies where two payoffs are equal: a grid with all bounds in it contains the extremes
    marks = np.concatenate([low.ravel(), high.ravel()])
    axes = [np.unique(np.r_[np.linspace(a, b, 5), marks[(marks >= a) & (marks <= b)]]) for a, b in zip(low.ravel(), high.ravel())]
    values = np.array([formula(u, theta, envy, guilt) for u in np.stack(np.meshgrid(*axes), -1).reshape(-1, n)])
    assert np.all(values >= lo - 1e-9) and np.all(values <= hi + 1e-9)
    assert values.min(axis=0) == pytest.approx(lo) and values.max(axis=0) == pytest.approx(hi)


# ------------------------------------------------------------------- by hand
def test_guilt_makes_cooperation_possible_but_not_certain():
    # cooperate against a cooperator if 3 >= 5 - 5 * guilt; defect against a defector whatever the guilt
    out = ip.trait_sweep(PD, what="guilt")
    assert out["what"] == "guilt" and out["thresholds"] == pytest.approx([2 / 5])
    assert [s["pure_nash"] for s in out["segments"]] == [[[D, D]], [[C, C], [D, D]]]


def test_ultimatum():
    # accept 2 against 8 only if 2 - 6 * envy >= 0
    out = ip.trait_sweep(lib.ultimatum(), what="envy")
    assert out["thresholds"] == pytest.approx([1 / 3])
    assert ["Greedy", "Accept any"] in out["segments"][0]["pure_nash"]
    assert out["segments"][1]["pure_nash"] == [["Fair", "Reject greedy"]]
    # only the responder's envy matters
    assert ip.trait_sweep(lib.ultimatum(), what="envy", vary=["Proposer"])["thresholds"] == []
    # a guilty enough proposer is fair by himself: 5 >= 8 - 6 * guilt
    assert ip.trait_sweep(lib.ultimatum(), what="guilt", vary=["Proposer"])["thresholds"] == pytest.approx([1 / 2])


def test_public_goods_average_over_the_others():
    # one of three stops giving: 1.8 -> 2.2, and 1 ahead of both others: 1.8 >= 2.2 - guilt
    out = ip.trait_sweep(lib.three_player_public_goods(), what="guilt")
    assert out["thresholds"] == pytest.approx([0.4])


@LOUD
@pytest.mark.parametrize("what", ["envy", "guilt"])
@pytest.mark.parametrize("shape, seed", [((2, 2), 0), ((3, 3), 1), ((3, 4), 2), ((2, 2, 2), 3), ((2, 3, 2), 4)])
def test_sweep_matches_brute_force(what, shape, seed):
    rng = np.random.default_rng(seed)
    game = Game(rng.integers(0, 10, (*shape, len(shape))).astype(float))
    theta, envy, guilt = random_traits(rng, game.n)
    vary = [0] if seed % 2 else None
    out = ip.trait_sweep(game, -1, 2, theta, vary=vary, envy=envy, guilt=guilt, what=what)
    for t in np.linspace(-0.997, 1.997, 80):
        level = {"envy": envy.copy(), "guilt": guilt.copy()}
        level[what][vary or slice(None)] = t
        expected = [list(game.profile_label(p)) for p in ip.pure_nash(ip.with_traits(game, theta, **level))]
        assert next(s for s in out["segments"] if t <= s["to"])["pure_nash"] == expected


# --------------------------------------------------------------- private types
def test_private_guilt():
    # a guilty type (guilt 0.8) cooperates if q * 3 + (1 - q) * 0 >= q * 1 + (1 - q) * 1, so q >= 1/3
    types = [{"name": "guilty", "theta": 0, "guilt": 0.8}, {"name": "selfish", "theta": 0}]
    bg = ip.unknown_traits(PD, types)
    assert ip.belief_sweep(bg, "guilty")["thresholds"] == pytest.approx([1 / 3])
    assert np.allclose(bg.U[0, 1][..., 0], ip.with_traits(PD, guilt=[0.8, 0]).U[..., 0])
    with pytest.raises(ValueError, match="guilt must be a finite number"):
        ip.unknown_traits(PD, [{"name": "x", "theta": 0, "guilt": "much"}])


@pytest.mark.parametrize("kw, msg", [
    ({"envy": [1, 2, 3]}, "envy must be"), ({"guilt": float("nan")}, "guilt must be"), ({"envy": "a lot"}, "envy must be")])
def test_bad_levels(kw, msg):
    with pytest.raises(ValueError, match=msg):
        ip.with_traits(PD, **kw)
    with pytest.raises(ValueError, match=msg):
        ip.trait_sweep(PD, **kw)


def test_bad_sweeps():
    with pytest.raises(ValueError, match="what must be"):
        ip.trait_sweep(PD, what="pride")
    with pytest.raises(ValueError, match="only for theta"):
        ip.trait_sweep(PD, what="envy", toward=[1])


# ------------------------------------------------------------------ interfaces
def test_command_line(tmp_path, capsys):
    path = tmp_path / "pd.json"
    path.write_text(json.dumps(ip.game_to_spec(PD)))
    main(["traits", str(path), "--sweep", "0", "1", "--what", "guilt"])
    assert json.loads(capsys.readouterr().out)["thresholds"] == [0.4]
    main(["traits", str(path), "--guilt", "0.5", "--envy", "0", "1"])
    assert [e["profile"] for e in json.loads(capsys.readouterr().out)["pure_nash"]] == [[C, C], [D, D]]


def test_mcp_tools():
    m = pytest.importorskip("interplay.mcp_server")
    assert m.trait_sweep_tool("ultimatum", what="envy")["thresholds"] == pytest.approx([1 / 3])
    out = m.apply_traits("prisoners_dilemma", guilt=0.5)
    assert len(out["pure_nash"]) == 2
    felt = ip.load_game(out["adjusted_game"])[0]
    assert np.allclose(felt.U, ip.with_traits(PD, guilt=0.5).U)
    types = [m.TraitType(name="guilty", theta=0, guilt=0.8), m.TraitType(name="selfish", theta=0)]
    assert m.belief_sweep_tool("prisoners_dilemma", types, "guilty")["thresholds"] == pytest.approx([1 / 3])


# ----------------------------------------------------------- unrealistic guilt
def test_guilt_of_one_or_more_is_pointed_out():
    with pytest.warns(UserWarning, match="guilt of 1 or more .Row."):
        ip.with_traits(PD, guilt=[1, 0.9])
    assert "Row" in ip.trait_equilibria(PD, guilt=[1.2, 0])["note"]
    assert "note" in ip.trait_sweep(PD, high=1.5, what="guilt") and "note" in ip.trait_sweep(PD, guilt=1)
    bg = ip.unknown_traits(PD, [{"name": "martyr", "theta": 0, "guilt": 2}, {"name": "selfish", "theta": 0}])
    assert "note" in ip.bayes_nash(bg) and "note" in ip.belief_sweep(bg, "martyr")


def test_no_note_without_reason(recwarn):
    ip.with_traits(PD, guilt=0.99, envy=3)
    assert "note" not in ip.trait_equilibria(PD, guilt=0.5)
    assert "note" not in ip.trait_sweep(PD, what="guilt") and "note" not in ip.trait_sweep(PD, what="envy", high=5)
    assert not [w for w in recwarn if "guilt" in str(w.message)]
