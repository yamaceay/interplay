"""Points raised in the review of 0.3.0, each against an independent check."""
import itertools
import json

import numpy as np
import pytest

import interplay as ip
from interplay import library as lib
from interplay.__main__ import main
from interplay.game import Game
from interplay.output import plain, tidy
from interplay.repeated import STRATEGIES, Machine

PD = lib.prisoners_dilemma()
CAFES, _ = ip.load_game({"payoffs": [[[6, 6], [2, 7]], [[7, 2], [3, 3]]]})
C, D = 0, 1


# ------------------------------------------------- does any candidate fit at all?
def play(opponent, rounds, seed):
    """(my move, their move) per round; I move at random, ``opponent(history, rng)`` answers."""
    rng, history = np.random.default_rng(seed), []
    for _ in range(rounds):
        history.append((int(rng.integers(2)), opponent(history, rng)))
    return history


def test_random_play_fits_nothing():
    coin = lambda history, rng: int(rng.integers(2))
    fits = [ip.learn_strategy(PD, 1, play(coin, 30, s), [C, C]) for s in range(200)]
    assert max(max(f["beliefs"].values()) for f in fits) > 0.99           # why fit is needed
    assert np.mean([f["fit"]["none_fit"] for f in fits]) > 0.85
    # so does a rule that is not random but is not a candidate either
    alternates = play(lambda history, rng: len(history) % 2, 30, 0)
    assert ip.learn_strategy(PD, 1, alternates, [C, C])["fit"]["none_fit"]


@pytest.mark.parametrize("name", STRATEGIES)
@pytest.mark.parametrize("rate, alarms", [(0.05, 0.01), (0.10, 0.02), (0.15, 0.05)])
def test_real_candidates_are_rarely_rejected(name, rate, alarms):
    """``noise`` stays at its default of 5%, whatever the true slip rate."""
    m = ip.repeated.machine(PD, 1, name, (C, C), (D, D))

    def slips(history, rng):
        q = 0
        for a, b in history:
            q = int(m.step[q, 2 * a + b])
        return int(m.play[q]) ^ int(rng.random() < rate)
    fits = [ip.learn_strategy(PD, 1, play(slips, 30, s), [C, C])["fit"] for s in range(150)]
    assert np.mean([f["none_fit"] for f in fits]) <= alarms
    if name == "tit_for_tat":
        assert np.mean([f["slip_rate"] for f in fits]) == pytest.approx(rate, abs=0.03)


def test_fit_by_hand():
    fit = ip.learn_strategy(PD, 1, [[C, C]] * 8 + [[C, D]] * 2, [C, C], candidates=["always_target"], noise=0.1)["fit"]
    # two or more slips in ten rounds at 10%: 1 - 0.9^10 - 10 * 0.1 * 0.9^9
    assert (fit["misses"], fit["rounds"], fit["none_fit"]) == (2, 10, False)
    assert fit["p_value"] == pytest.approx(1 - 0.9 ** 10 - 0.9 ** 9)
    # ten coin flips against two misses averaged over slip rates s with density 9 (1 - s)^8
    s = (np.arange(200_000) + 0.5) / 200_000
    marginal = np.mean(s ** 2 * (1 - s) ** 8 * 9 * (1 - s) ** 8)
    assert fit["random_play"] == pytest.approx(2 ** -10 / (2 ** -10 + marginal)) and fit["slip_rate"] == 0.2
    empty = ip.learn_strategy(PD, 1, [], [C, C])["fit"]
    assert empty["p_value"] == 1 and empty["random_play"] == pytest.approx(0.5) and not empty["none_fit"]
    exact = ip.learn_strategy(PD, 1, [[D, C], [C, D]], [C, C], noise=0)["fit"]
    assert exact["strategy"] in ("grim_trigger", "tit_for_tat") and exact["p_value"] == 1


def test_best_reply_passes_the_warning_on():
    history = play(lambda h, rng: len(h) % 2, 30, 1)
    assert ip.best_reply(PD, 1, history, [C, C], 0.9)["fit"] == ip.learn_strategy(PD, 1, history, [C, C])["fit"]


# -------------------------------------------------------- exact patience thresholds
def test_single_point_is_found():
    out = ip.patience_sweep(CAFES, "tit_for_tat", [C, C])
    assert out["exact"] and out["thresholds"] == pytest.approx([1 / 4])
    assert [(s["nash"], s["subgame_perfect"]) for s in out["segments"]] == [(False, False), (True, False)]
    (point,) = out["isolated"]
    assert point["at"] == pytest.approx(1 / 4) and point["nash"] and point["subgame_perfect"]
    assert ip.patience_sweep(PD, "tit_for_tat", [C, C])["isolated"] == []


def random_case(seed):
    """Player 1 uses a policy that is optimal at one random patience against player 2's random
    machine, and player 2 doesn't care. So it's an equilibrium there, up to some threshold."""
    rng = np.random.default_rng(seed)
    shape = (2, int(rng.integers(2, 4)))
    U = np.zeros((*shape, 2))
    U[..., 0] = rng.integers(0, 10, size=shape)
    game, q = Game(U), int(rng.integers(3, 7))
    theirs = Machine(rng.integers(0, shape[1], q), rng.integers(0, q, (q, int(np.prod(shape)))))
    d = rng.uniform(0.05, 0.95)
    best = max(itertools.product(range(shape[0]), repeat=q), key=lambda plan: total(U[..., 0], theirs, plan, d).sum())
    return game, [Machine(best, theirs.step), theirs], d


def total(u, theirs, plan, d):
    """Value of a plan from every state, by adding up a long stream."""
    q = len(plan)
    now, nxt = np.empty(q), np.empty(q, int)
    for s in range(q):
        now[s] = u[plan[s], theirs.play[s]]
        nxt[s] = theirs.step[s, plan[s] * u.shape[1] + theirs.play[s]]
    P = np.eye(q)[nxt]
    return (1 - d) * np.linalg.solve(np.eye(q) - d * P, now)


@pytest.mark.parametrize("block", range(8))
def test_sweep_matches_every_possible_plan(block):
    changes = 0
    for seed in range(40 * block, 40 * (block + 1)):
        game, machines, d0 = random_case(seed)
        out = ip.patience_sweep(game, machines, [0, 0], [0, 0])
        assert out["exact"]
        changes += len(out["thresholds"])
        cuts = out["thresholds"] + [p["at"] for p in out["isolated"]]
        plans = list(itertools.product(range(game.shape[0]), repeat=len(machines[1].play)))
        for d in [d0, *np.linspace(0.005, 0.985, 50)]:
            if any(abs(d - t) < 1e-6 for t in cuts):
                continue
            seg = next(s for s in out["segments"] if d <= s["to"])
            mine = total(game.U[..., 0], machines[1], machines[0].play, d)
            top = max(total(game.U[..., 0], machines[1], p, d)[0] for p in plans)
            assert seg["nash"] == (mine[0] >= top - 1e-9), (seed, d)
    assert changes > 5


@pytest.mark.parametrize("seed", [223698, 343818])
def test_window_between_grid_points(seed):
    """The threats become credible and stop being so between two of the 101 values of delta
    that 0.3.0 looked at, so it missed the window."""
    game, machines, _ = random_case(seed)
    out = ip.patience_sweep(game, machines, [0, 0], [0, 0])
    grid = np.linspace(0, 0.99, 101)
    (w,) = [s for s in out["segments"] if s["subgame_perfect"] and not any(s["from"] <= d <= s["to"] for d in grid)]
    theirs, mine = machines[1], machines[0].play
    plans = list(itertools.product(range(2), repeat=len(mine)))
    reached = [0]
    for q in reached:
        reached += [r for r in dict.fromkeys(theirs.step[q].tolist()) if r not in reached]

    def credible(d):
        values = np.array([total(game.U[..., 0], theirs, plan, d) for plan in plans])
        return bool(np.all(total(game.U[..., 0], theirs, mine, d)[reached] >= values.max(axis=0)[reached] - 1e-12))
    assert credible((w["from"] + w["to"]) / 2)
    assert not credible(w["from"] - 1e-4) and not credible(w["to"] + 1e-4)


@pytest.mark.parametrize("rounds, exact", [(1, True), (5, True), (50, True), (200, False)])
def test_long_punishments(rounds, exact):
    # punishing for k rounds deters if delta + ... + delta^k >= 1
    out = ip.patience_sweep(PD, "grim_trigger", [C, C], punish_rounds=rounds)
    assert out["exact"] == exact
    if rounds == 1:
        assert out["thresholds"] == []
    else:
        (t,) = out["thresholds"]
        assert sum(t ** np.arange(1, rounds + 1)) == pytest.approx(1, abs=1e-8)


# ----------------------------------------------- interval payoffs with private traits
TYPES = [{"name": "kind", "theta": 0.6, "prob": 0.7}, {"name": "spiteful", "theta": -0.4, "prob": 0.3}]


@pytest.mark.parametrize("seed", range(25))
def test_robust_equilibria(seed):
    rng = np.random.default_rng(seed)
    mid, half = rng.integers(0, 9, (2, 2, 2)).astype(float), rng.uniform(0, 1.2, (2, 2, 2))
    bg = ip.unknown_traits(Game(mid, U_low=mid - half, U_high=mid + half), TYPES)
    for e in ip.bayes_nash(bg)["pure"]:
        plan = [[list(e["by_type"][p][t]["plays"])[0] for t in ("kind", "spiteful")] for p in bg.players]
        survives = True
        for corner in itertools.product((-1, 1), repeat=8):       # linear in payoffs: corners suffice
            game = Game(mid + half * np.reshape(corner, mid.shape))
            plans = [[list(x["by_type"][p][t]["plays"])[0] for t in ("kind", "spiteful")] for x in
                     _pure(ip.unknown_traits(game, TYPES)) for p in bg.players]
            survives &= plan in [plans[k:k + 2] for k in range(0, len(plans), 2)]
            if not survives:
                break
        assert e["robust"] == survives


def _pure(bg):
    from interplay.bayesian import _beliefs, _plan_gains, _plans
    plans = _plans(bg)
    ok = np.all(_plan_gains(bg, plans, _beliefs(bg)) <= 1e-9, axis=0)
    return [{"by_type": {bg.players[i]: {t: {"plays": {bg.strategies[i][plans[i][s[i]][k]]: 1.0}}
                                         for k, t in enumerate(bg.types[i])} for i in range(2)}} for s in np.argwhere(ok)]


def test_robust_belief_intervals():
    game = Game(PD.U, U_low=PD.U - 0.05, U_high=PD.U + 0.05)
    types = [[{"name": "fair", "theta": 0.8, "rules": [{"when": {1 - i: D}, "theta": 0}]},
              {"name": "selfish", "theta": 0}] for i in range(2)]
    out = ip.belief_sweep(ip.unknown_traits(game, types), "fair")
    trusting = next(e for e in out["equilibria"] if e["from"] > 0)
    assert trusting["from"] == pytest.approx(5 / 7) and trusting["robust"]["from"] > 5 / 7
    for q, expected in ((trusting["robust"]["from"] + 0.01, True), (trusting["robust"]["from"] - 0.01, False)):
        at = [[{**t, "prob": q if t["name"] == "fair" else 1 - q} for t in ts] for ts in types]
        found = [e["robust"] for e in ip.bayes_nash(ip.unknown_traits(game, at))["pure"]
                 if list(e["by_type"][game.players[0]]["fair"]["plays"]) == [trusting["plan"][game.players[0]]["fair"]]]
        assert found == [expected]
    assert "robust" not in ip.belief_sweep(ip.unknown_traits(PD, types), "fair")["equilibria"][0]


# -------------------------------------------------------------------- tidy output
def test_tidy():
    assert [tidy(x) for x in (2.000000028, 6.999999993, -1e-12, 5.25)] == [2.0, 7.0, 0.0, 5.25]
    assert tidy(1 / 3) == pytest.approx(1 / 3, abs=1e-12)          # thresholds can be fed back in
    assert plain({"a": np.float64(1.00000001), "b": (np.int64(3), True, "x", None)}) == {"a": 1.0, "b": [3, True, "x", None]}
    assert str(tidy(-1e-12)) == "0.0"


def test_command_line_shows_no_solver_noise(tmp_path, capsys):
    path = tmp_path / "g.json"
    path.write_text(json.dumps(ip.game_to_spec(lib.chicken())))
    main(["tradeoff", str(path), "--frontier"])
    assert [list(p["payoffs"].values()) for p in json.loads(capsys.readouterr().out)] == [[2, 7], [5.25, 5.25], [7, 2]]
