"""MCP server tests: in-process client for breadth, real stdio / HTTP subprocesses
for the transports. Skipped when the optional `mcp` dependency is missing."""
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np
import pytest

mcp_pkg = pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

from interplay import library as lib  # noqa: E402
from interplay.bayesian import MAX_PLAN_PROFILES  # noqa: E402
from interplay.mcp_server import MAX_CELLS, mcp  # noqa: E402
from interplay.spec import game_to_spec  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))
pytestmark = pytest.mark.anyio

TOOLS = {"analyze_game", "check_strategy", "eliminate_dominated", "elimination_orders",
         "find_equilibria", "correlated_equilibrium", "pareto_tradeoff", "pareto_frontier",
         "bargaining_solution", "apply_traits", "trait_sweep",
         "unknown_traits", "belief_sweep", "repeated_game", "repeated_strategies",
         "learn_strategy", "best_reply", "solve_tree", "solve_zero_sum_tree", "learn_tree", "trembling_hand", "mediate_tree", "analyze_tree", "tree_sweep",
         "payoff_sensitivity", "simulate_dynamics", "list_library_games", "get_game_spec"}
GAME_TOOLS = sorted(TOOLS - {"list_library_games", "solve_tree", "solve_zero_sum_tree", "learn_tree", "trembling_hand", "mediate_tree", "analyze_tree", "tree_sweep"})
KINDS = [{"name": "kind", "theta": 0.8}, {"name": "selfish", "theta": 0}]
CAFE = json.load(open(os.path.join(ROOT, "examples", "price_war_spec.json")))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    async with Client(mcp) as c:
        yield c


async def ok(client, tool, args):
    r = await client.call_tool(tool, args)
    assert not r.is_error, r.content[0].text if r.content else r
    json.dumps(r.structured_content)            # strictly JSON-serialisable
    return r.structured_content


async def err(client, tool, args):
    r = await client.call_tool(tool, args)
    assert r.is_error, f"{tool} should have failed: {r.structured_content}"
    return r.content[0].text


# ----------------------------------------------------------------- surface
async def test_tool_surface(client):
    tools = (await client.list_tools()).tools
    assert {t.name for t in tools} == TOOLS
    for t in tools:
        assert t.description and len(t.description) > 40, t.name
        assert t.annotations.read_only_hint and not t.annotations.destructive_hint
        assert t.annotations.idempotent_hint and not t.annotations.open_world_hint
        assert t.input_schema["type"] == "object"
        if t.name in GAME_TOOLS:
            assert "game" in t.input_schema["required"]


async def test_resources(client):
    res = await client.list_resources()
    assert [str(r.uri) for r in res.resources] == ["interplay://schema/game-spec"]
    schema = json.loads((await client.read_resource("interplay://schema/game-spec")).contents[0].text)
    assert schema["required"] == ["players", "strategies", "outcomes"]
    tpl = await client.list_resource_templates()
    assert [t.uri_template for t in tpl.resource_templates] == ["interplay://library/{name}"]
    spec = json.loads((await client.read_resource("interplay://library/chicken")).contents[0].text)
    assert spec["players"] == ["P1", "P2"] and len(spec["outcomes"]) == 4


async def test_unknown_library_resource(client):
    with pytest.raises(Exception):
        await client.read_resource("interplay://library/nope")


async def test_list_library_games(client):
    out = await ok(client, "list_library_games", {})
    assert set(out) == set(lib.ALL) and all(out.values())


# -------------------------------------------- every tool on every library game
@pytest.mark.parametrize("name", sorted(lib.ALL))
@pytest.mark.parametrize("tool", GAME_TOOLS)
async def test_every_tool_on_every_library_game(client, tool, name):
    args = {"game": name}
    if tool == "check_strategy":
        args |= {"player": 0, "strategy": 0}
    if tool == "simulate_dynamics":
        args |= {"iterations": 200}
    if tool in ("unknown_traits", "belief_sweep"):
        args |= {"types": KINDS}
        if np.prod(np.array(lib.ALL[name]().shape, float) ** 2) > MAX_PLAN_PROFILES:
            assert "too many pure plans" in await err(client, tool, args | ({"type": "kind"} if tool == "belief_sweep" else {}))
            return
    if tool == "repeated_strategies":
        zeros = [0] * lib.ALL[name]().n
        args |= {"target": zeros, "punishment": zeros}
    if tool == "learn_strategy":
        zeros = [0] * lib.ALL[name]().n
        args |= {"player": 0, "target": zeros, "punishment": zeros, "history": [zeros, zeros]}
    if tool == "best_reply":
        zeros = [0] * lib.ALL[name]().n
        args |= {"player": 0, "target": zeros, "punishment": zeros, "history": [zeros], "delta": 0.9}
        if len(zeros) != 2:
            assert "2-player" in await err(client, tool, args)
            return
    if tool == "belief_sweep":
        args |= {"type": "kind"} | ({"vary": [0]} if name == "three_player_public_goods" else {})
    await ok(client, tool, args)


# ------------------------------------------------------- correctness via MCP
async def test_pd_eliminates_to_defect(client):
    out = await ok(client, "eliminate_dominated", {"game": "prisoners_dilemma", "by": "pure"})
    assert out["solved"] and out["survivors"] == {"Row": ["Defect"], "Col": ["Defect"]}
    assert out["rounds"][0][0]["margin"] > 0


async def test_mixed_dominance_certificate(client):
    out = await ok(client, "check_strategy",
                   {"game": "mixed_dominance_example", "player": "P1", "strategy": "Middle"})
    c = out["certificate"]
    assert out["dominated"] and c["by"] == "mixed" and c["margin"] == pytest.approx(0.5)
    assert c["mixture"] == pytest.approx({"Top": 0.5, "Bottom": 0.5})


async def test_undominated_gets_belief_witness(client):
    out = await ok(client, "check_strategy", {"game": "battle_of_sexes", "player": 1, "strategy": "Opera"})
    assert not out["dominated"] and out["margin"] <= 0
    assert sum(out["best_response_to"].values()) == pytest.approx(1)


async def test_elimination_orders_legacy_game(client):
    out = await ok(client, "elimination_orders", {"game": "legacy_payoff"})
    assert out["n_terminals"] == 4 and out["order_dependent"] and not out["truncated"]
    small = await ok(client, "elimination_orders", {"game": "guess_two_thirds", "max_states": 3})
    assert small["truncated"]


async def test_battle_of_sexes_equilibria(client):
    out = await ok(client, "find_equilibria", {"game": "battle_of_sexes"})
    assert out["pure_nash"] == [["Opera", "Opera"], ["Football", "Football"]]
    assert len(out["nash"]) == 3 and all(e["nash_gap"] < 1e-8 for e in out["nash"])


async def test_three_player_equilibria_note(client):
    out = await ok(client, "find_equilibria", {"game": "three_player_public_goods"})
    assert out["pure_nash"] == [["Keep", "Keep", "Keep"]] and "mixed_nash_note" in out


async def test_chicken_correlated(client):
    best = await ok(client, "correlated_equilibrium", {"game": "chicken"})
    assert sum(best["payoffs"].values()) == pytest.approx(10.5)
    assert best["gaps"]["ce_gap"] < 1e-8
    worst = await ok(client, "correlated_equilibrium", {"game": "chicken", "maximize": False})
    assert sum(worst["payoffs"].values()) < 10.5
    egal = await ok(client, "correlated_equilibrium", {"game": "chicken", "objective": "egalitarian"})
    assert egal["payoffs"]["P1"] == pytest.approx(egal["payoffs"]["P2"])


async def test_tradeoff_via_mcp(client):
    vals = []
    for a in (0, 0.25, 0.5, 0.75, 1):
        out = await ok(client, "pareto_tradeoff", {"game": "chicken", "alpha": a})
        assert out["pareto_verified"] and out["favors"] == "P1"
        vals.append(out["payoffs"]["P1"])
    assert vals == sorted(vals) and vals[0] == pytest.approx(2) and vals[-1] == pytest.approx(7)
    named = await ok(client, "pareto_tradeoff",
                     {"game": CAFE, "alpha": 1, "player_a": "Café B", "player_b": "Café A", "over": "pure"})
    assert named["favors"] == "Café B"
    w = await ok(client, "pareto_tradeoff", {"game": "three_player_public_goods", "weights": [1, 1, 1]})
    assert "alpha" not in w


async def test_frontier_via_mcp(client):
    out = await ok(client, "pareto_frontier", {"game": "chicken"})
    pts = [v for p in out["points"] for v in p["payoffs"].values()]
    assert pts == pytest.approx([2, 7, 5.25, 5.25, 7, 2])


async def test_bargaining_via_mcp(client):
    out = await ok(client, "bargaining_solution", {"game": "chicken", "over": "hull", "alpha": 0.9})
    assert list(out["payoffs"].values()) == pytest.approx([6.5, 4], abs=1e-5)
    assert out["optimality_gap"] < 1e-6 and out["pareto_verified"]
    w = await ok(client, "bargaining_solution",
                 {"game": "three_player_public_goods", "weights": [1, 1, 1], "over": "hull"})
    assert "alpha" not in w and min(w["gains"].values()) > 0


async def test_traits_via_mcp(client):
    out = await ok(client, "trait_sweep", {"game": "prisoners_dilemma"})
    assert out["thresholds"] == pytest.approx([0.25, 2 / 3])
    rule = {"player": "Row", "when": {"Col": "Defect"}, "theta": 0}
    mirror = {"player": "Col", "when": {"Row": "Defect"}, "theta": 0}
    out = await ok(client, "apply_traits", {"game": "prisoners_dilemma", "theta": 0.8, "rules": [rule, mirror]})
    assert [e["profile"] for e in out["pure_nash"]] == [["Cooperate"] * 2, ["Defect"] * 2]
    # the adjusted game feeds the other tools
    again = await ok(client, "find_equilibria", {"game": out["adjusted_game"]})
    assert again["pure_nash"] == [["Cooperate"] * 2, ["Defect"] * 2]
    one = await ok(client, "trait_sweep", {"game": "prisoners_dilemma", "vary": ["Row"], "low": 0})
    assert one["segments"][-1]["pure_nash"] == [["Cooperate", "Defect"]]


async def test_unknown_traits_via_mcp(client):
    def types(me, other):
        return [{"name": "fair", "theta": 0.8, "prob": 0.9, "rules": [{"when": {other: "Defect"}, "theta": 0}]},
                {"name": "selfish", "theta": 0, "prob": 0.1}]
    args = {"game": "prisoners_dilemma", "types": [types("Row", "Col"), types("Col", "Row")]}
    out = await ok(client, "belief_sweep", args | {"type": "fair"})
    assert out["thresholds"] == pytest.approx([5 / 7])
    out = await ok(client, "unknown_traits", args)
    assert len(out["pure"]) == 2 and all(e["gap"] < 1e-8 for e in out["pure"] + out["mixed"])
    joint = await ok(client, "unknown_traits", args | {"prior": [[0.5, 0], [0, 0.5]]})
    assert len(joint["pure"]) == 2


async def test_repeated_via_mcp(client):
    coop = ["Cooperate", "Cooperate"]
    out = await ok(client, "repeated_game", {"game": "prisoners_dilemma", "profile": coop, "payoffs": [3, 3]})
    assert out["profiles"][0]["sufficient"] == pytest.approx(0.5) and out["folk_theorem"]["sustainable"]
    out = await ok(client, "repeated_game", {"game": "prisoners_dilemma", "top": 1})
    assert out["n_profiles"] == 4 and len(out["profiles"]) == 1
    args = {"game": "prisoners_dilemma", "target": coop, "strategies": "tit_for_tat"}
    assert (await ok(client, "repeated_strategies", args))["thresholds"] == pytest.approx([2 / 3])
    at = await ok(client, "repeated_strategies", args | {"delta": 0.8})
    assert at["nash"] and not at["subgame_perfect"] and "weak_point" in at
    out = await ok(client, "learn_strategy", {"game": "prisoners_dilemma", "player": "Col", "target": coop,
                                              "history": [["Defect", "Cooperate"], ["Cooperate", "Defect"]],
                                              "candidates": ["tit_for_tat", "always_target"], "noise": 0.1})
    assert out["beliefs"]["tit_for_tat"] == pytest.approx(0.9)


async def test_best_reply_via_mcp(client):
    out = await ok(client, "best_reply", {"game": "prisoners_dilemma", "player": "Col", "delta": 0.9, "history": [],
                                          "target": ["Cooperate"] * 2, "prior": [0.9, 0.1],
                                          "candidates": ["tit_for_tat", "always_target"]})
    assert out["best_move"] == "Defect" and out["is_test"] and out["value"] == pytest.approx(3.119)


async def test_cafe_sensitivity(client):
    out = await ok(client, "payoff_sensitivity", {"game": CAFE})
    assert out["has_intervals"] and len(out["questions"]) == 1 and "below 3" in out["questions"][0]
    assert out["robust_survivors"]["Café A"] == ["Match", "Discount"]
    exact = await ok(client, "payoff_sensitivity", {"game": "chicken"})
    assert exact["has_intervals"] is False


@pytest.mark.parametrize("method", ["regret_matching", "swap_regret_matching", "fictitious_play",
                                    "replicator", "logit_qre"])
async def test_dynamics(client, method):
    out = await ok(client, "simulate_dynamics", {"game": "rock_paper_scissors", "method": method,
                                                  "iterations": 3000})
    if method == "logit_qre":
        assert out["nash_gap"] < 1e-6
    elif method == "fictitious_play":
        assert out["nash_gap_of_average"] < 0.05
    elif method == "regret_matching":
        assert out["joint_gaps"]["cce_gap"] < 0.05
    elif method == "swap_regret_matching":
        assert out["joint_gaps"]["ce_gap"] < 0.05


async def test_analyze_json_and_markdown(client):
    rep = await ok(client, "analyze_game", {"game": CAFE})
    assert "robust" in rep and rep["game"]["players"] == ["Café A", "Café B"]
    md = await ok(client, "analyze_game", {"game": "chicken", "format": "markdown"})
    assert md["markdown"].startswith("# Game")


async def test_get_game_spec_roundtrip(client):
    spec = await ok(client, "get_game_spec", {"game": "stag_hunt"})
    again = await ok(client, "find_equilibria", {"game": spec})
    direct = await ok(client, "find_equilibria", {"game": "stag_hunt"})
    assert again == direct


# --------------------------------------------------------------- formats
async def test_input_formats_agree(client):
    g = lib.prisoners_dilemma()
    A, B = g.U[..., 0].tolist(), g.U[..., 1].tolist()
    outs = []
    for game in (game_to_spec(g), {"payoffs": g.U.tolist()}, {"bimatrix": [A, B]}, g.U.tolist()):
        outs.append((await ok(client, "find_equilibria", {"game": game}))["pure_nash"])
    assert outs[1:] == [[["s1", "s1"]]] * 3 and outs[0] == [["Defect", "Defect"]]


async def test_legacy_payoff_json(client):
    out = await ok(client, "elimination_orders",
                   {"game": json.load(open(os.path.join(ROOT, "examples", "legacy_4x4.json"))), "step": "player"})
    assert out["n_terminals"] == 2


# ----------------------------------------------------------------- errors
def _spec(**kw):
    s = game_to_spec(lib.prisoners_dilemma())
    s.update(kw)
    return s


@pytest.mark.parametrize("tool, args, msg", [
    ("find_equilibria", {"game": "nope"}, "unknown library game"),
    ("find_equilibria", {"game": {"players": ["A"], "strategies": [["x"]], "outcomes": []}}, "at least 2 players"),
    ("find_equilibria", {"game": _spec(outcomes=[])}, "missing 4 outcome"),
    ("find_equilibria", {"game": {"payoffs": [1, 2]}}, "invalid game"),
    ("find_equilibria", {"game": 5}, "validation error"),
    ("find_equilibria", {}, "validation error"),
    ("check_strategy", {"game": "chicken", "player": "Zed", "strategy": 0}, "unknown player"),
    ("check_strategy", {"game": "chicken", "player": 7, "strategy": 0}, "out of range"),
    ("check_strategy", {"game": "chicken", "player": 0, "strategy": "Fly"}, "no strategy 'Fly'"),
    ("check_strategy", {"game": "chicken", "player": 0, "strategy": 9}, "out of range"),
    ("pareto_tradeoff", {"game": "chicken", "alpha": 1.5}, "less than or equal"),
    ("pareto_tradeoff", {"game": "chicken", "player_a": 0, "player_b": 0}, "distinct"),
    ("pareto_tradeoff", {"game": "chicken", "weights": [1, -1]}, "non-negative"),
    ("pareto_tradeoff", {"game": "chicken", "over": "everything"}, "validation error"),
    ("pareto_tradeoff", {"game": _spec(scale="ordinal")}, "ordinal"),
    ("correlated_equilibrium", {"game": _spec(scale="ordinal")}, "ordinal"),
    ("bargaining_solution", {"game": _spec(scale="ordinal")}, "ordinal"),
    ("apply_traits", {"game": _spec(scale="ordinal")}, "ordinal"),
    ("trait_sweep", {"game": _spec(scale="ordinal")}, "ordinal"),
    ("apply_traits", {"game": "chicken", "theta": [1, 2, 3]}, "theta must be"),
    ("apply_traits", {"game": "chicken", "rules": [{"player": "Zed", "theta": 1}]}, "unknown player"),
    ("apply_traits", {"game": "chicken", "rules": [{"player": 0, "theta": 1, "if": {}}]}, "validation error"),
    ("trait_sweep", {"game": "chicken", "low": 1, "high": 0}, "low < high"),
    ("unknown_traits", {"game": _spec(scale="ordinal"), "types": KINDS}, "ordinal"),
    ("unknown_traits", {"game": "chicken", "types": []}, "non-empty"),
    ("unknown_traits", {"game": "chicken", "types": [{"name": "x"}]}, "validation error"),
    ("unknown_traits", {"game": "chicken", "types": [{"name": "x", "theta": 0, "prob": 0.4}]}, "sum to 0.4"),
    ("unknown_traits", {"game": "chicken", "types": KINDS, "prior": [[1, 2], [3]]}, "prior"),
    ("belief_sweep", {"game": "chicken", "types": KINDS, "type": "rude"}, "no player has type"),
    ("repeated_game", {"game": _spec(scale="ordinal")}, "ordinal"),
    ("repeated_game", {"game": "chicken", "profile": ["Swerve"]}, "one strategy per player"),
    ("repeated_game", {"game": "chicken", "payoffs": [1]}, "2 finite numbers"),
    ("repeated_strategies", {"game": "chicken", "target": [0, 0]}, "punishment"),
    ("best_reply", {"game": _spec(scale="ordinal"), "player": 0, "target": [0, 0], "delta": 0.5, "history": []}, "ordinal"),
    ("best_reply", {"game": "prisoners_dilemma", "player": 0, "target": [0, 0], "delta": 1, "history": []}, "less than 1"),
    ("learn_strategy", {"game": "prisoners_dilemma", "player": 0, "target": [0, 0], "history": [[1, 0]],
                        "candidates": ["always_target"], "noise": 0}, "no candidate explains"),
    ("repeated_strategies", {"game": "prisoners_dilemma", "target": [0, 0], "delta": 1}, "less than 1"),
    ("repeated_strategies", {"game": "prisoners_dilemma", "target": [0, 0], "strategies": "nice"}, "validation error"),
    ("belief_sweep", {"game": "three_player_public_goods", "types": KINDS, "type": "kind"}, "one player"),
    ("trait_sweep", {"game": "chicken", "vary": [0], "toward": [0]}, "nothing to vary"),
    ("bargaining_solution", {"game": "chicken", "rule": "coin_flip"}, "validation error"),
    ("bargaining_solution", {"game": "chicken", "disagreement": [99, 99]}, "disagreement"),
    ("bargaining_solution", {"game": "chicken", "disagreement": [1]}, "2 finite numbers"),
    ("eliminate_dominated", {"game": _spec(scale="ordinal")}, "ordinal"),
    ("analyze_game", {"game": _spec(scale="ordinal"), "format": "markdown"}, "ordinal"),
    ("simulate_dynamics", {"game": "chicken", "iterations": 10 ** 7}, "less than or equal"),
    ("simulate_dynamics", {"game": "chicken", "method": "magic"}, "validation error"),
    ("elimination_orders", {"game": "chicken", "max_states": 0}, "greater than or equal"),
    ("payoff_sensitivity", {"game": "chicken", "top": 0}, "greater than or equal"),
])
async def test_errors_are_tool_errors(client, tool, args, msg):
    text = await err(client, tool, args)
    assert msg in text, text


async def test_size_limit(client):
    big = {"payoffs": np.zeros((65, 65, 2)).tolist()}
    assert "strategies per player" in await err(client, "find_equilibria", {"game": big})
    cube = {"payoffs": np.zeros((17, 17, 17, 3)).tolist()}
    assert str(MAX_CELLS) in await err(client, "find_equilibria", {"game": cube})


async def test_ordinal_games_still_get_pure_answers(client):
    spec = _spec(scale="ordinal")
    out = await ok(client, "eliminate_dominated", {"game": spec, "by": "pure"})
    assert out["survivors"]["Row"] == ["Defect"]
    rep = await ok(client, "analyze_game", {"game": spec})
    assert "note" in rep and "iesds_mixed" not in rep
    chk = await ok(client, "check_strategy", {"game": spec, "player": "Row", "strategy": "Cooperate"})
    assert chk["certificate"]["by"] == "pure"
    assert (await ok(client, "pareto_tradeoff", {"game": spec, "over": "pure"}))["pareto_verified"]


async def test_server_survives_errors(client):
    await err(client, "find_equilibria", {"game": "nope"})
    assert (await ok(client, "find_equilibria", {"game": "chicken"}))["pure_nash"]


# --------------------------------------------------------------- transports
def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return env


async def test_stdio_transport():
    params = StdioServerParameters(command=sys.executable, args=["-m", "interplay.mcp_server"],
                                   env=_env(), cwd=ROOT)
    async with Client(params) as c:
        assert {t.name for t in (await c.list_tools()).tools} == TOOLS
        r = await c.call_tool("pareto_tradeoff", {"game": "chicken", "alpha": 0.5})
        assert not r.is_error and r.structured_content["payoffs"]["P1"] == pytest.approx(5.25)
        bad = await c.call_tool("find_equilibria", {"game": "nope"})
        assert bad.is_error


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_http_transport():
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "interplay.mcp_server", "--http", "--port", str(port)],
                            env=_env(), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("HTTP server did not start")
        async with Client(f"http://127.0.0.1:{port}/mcp") as c:
            r = await c.call_tool("find_equilibria", {"game": "battle_of_sexes"})
            assert not r.is_error and len(r.structured_content["nash"]) == 3
    finally:
        proc.terminate()
        proc.wait(timeout=10)
