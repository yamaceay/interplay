"""MCP server exposing interplay's solvers as tools.

Run:  interplay-mcp            (stdio; or `python -m interplay.mcp_server`)
      interplay-mcp --http [--host 127.0.0.1] [--port 8000]   (streamable HTTP at /mcp)

Every tool takes a ``game`` argument in any format ``interplay.spec.load_game``
accepts: a GameSpec ({"players", "strategies", "outcomes"}), a compact tensor
({"payoffs": [...]} or {"bimatrix": [A, B]}), or a library name string such as
"chicken". All tools are read-only and deterministic. Bad input comes back as
a tool error (is_error=True) with a message saying what to fix.
"""
from __future__ import annotations

import argparse
import json
import math
from importlib import resources
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import __version__
from . import dominance as D
from . import dynamics as Dyn
from . import equilibria as E
from . import library
from .analyze import analyze, to_markdown
from .bargaining import bargaining_solution
from .bayesian import bayes_nash, belief_sweep, unknown_traits
from .counterfactual import cfr
from .guide import _analyze_tree
from .mediator import learn_mediator, mediator
from .mistakes import _trembling
from .output import tidy
from .repeated import STRATEGIES, critical_discount, folk_theorem, learn_strategy, patience_sweep, repeated_strategies
from .reply import best_reply
from .sensitivity import elicitation_targets, questions, robust_vs_nominal
from .sequence import solve_zero_sum
from .spec import SpecError, game_to_spec, load_game
from .tradeoff import pareto_frontier, pareto_tradeoff
from .traits import _felt, trait_equilibria, trait_sweep
from .tree import _report, load_tree, tree_sweep

# ------------------------------------------------------------------ limits
MAX_PLAYERS = 6
MAX_CELLS = 4096          # pure profiles
MAX_STRATEGIES = 64       # per player
MAX_SUPPORT_ENUM = 16     # m1 + m2 for mixed Nash enumeration
MAX_GRAPH_STATES = 20000
MAX_ITERS = 50000
MAX_TYPES = 6              # per player
MAX_TREE_NODES = 3000
MAX_TREE_ROWS = 600        # Lemke tableau: well under a second a run

GameArg = Annotated[
    dict[str, Any] | list[Any] | str,
    Field(description="The game: a GameSpec object {players, strategies, outcomes}, a compact "
                      "object {payoffs: tensor of shape (m_1,...,m_n,n)} or {bimatrix: [A, B]}, "
                      "or the name of a library game (see list_library_games)."),
]
TreeArg = Annotated[
    dict[str, Any] | str,
    Field(description="The game tree: {players: [names], root: node}. A node is {player, actions: {name: node}}, "
                      "or {chance: {name: {prob, then: node}}}, or {payoffs: [one per player]}; a payoff you are unsure about can be a range [low, high]. Decisions a player "
                      "cannot tell apart share the same `info` name and the same actions. Or a built-in tree: "
                      + ", ".join(library.TREES) + "."),
]
PlayerArg = Annotated[str | int, Field(description="Player name, or 0-based index.")]


class TraitRule(BaseModel):
    """Overrides a trait in some outcomes; later rules win."""
    model_config = ConfigDict(extra="forbid")
    player: str | int = Field(description="Whose trait this is (name or index).")
    theta: float = Field(allow_inf_nan=False, description="The trait value while the rule applies.")
    toward: str | int | None = Field(None, description="Toward which player; default everyone else.")
    when: dict[str, str | int] = Field(default_factory=dict, description="Outcomes it applies to, as "
                                       "{player: strategy}, e.g. {\"Col\": \"Defect\"}; default always.")


class TypeRule(BaseModel):
    """Overrides this type's trait in some outcomes; later rules win."""
    model_config = ConfigDict(extra="forbid")
    theta: float = Field(allow_inf_nan=False)
    toward: str | int | None = Field(None, description="Toward which player; default everyone else.")
    when: dict[str, str | int] = Field(default_factory=dict, description="{player: strategy}; default always.")


class TraitType(BaseModel):
    """One possible private trait of a player."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, description="e.g. \"cooperative\"")
    theta: float | list[float] = Field(description="Concern for others' payoffs: > 0 cooperative, 0 selfish, "
                                       "< 0 spiteful. One number, or one per player.")
    envy: float = Field(0.0, allow_inf_nan=False, description="Dislike of getting less than others.")
    guilt: float = Field(0.0, allow_inf_nan=False, description="Dislike of getting more than others; realistic below 1.")
    prob: float | None = Field(None, ge=0, le=1, description="Probability; omit for all types = equally likely.")
    rules: list[TypeRule] = Field(default_factory=list, max_length=100)


TypesArg = Annotated[
    list[TraitType] | list[list[TraitType]],
    Field(max_length=MAX_TYPES, description="Possible traits: one list of types shared by all players, or one list per player."),
]
ThetaArg = Annotated[
    float | list[float] | list[list[float]],
    Field(description="How much players value others' payoffs: > 0 cooperative, 0 selfish, < 0 spiteful. "
                      "One number for everyone, one per player, or a matrix theta[i][j] = i's concern for j."),
]
EnvyArg = Annotated[float | list[float], Field(description="Dislike of getting less than the others (inequality aversion), "
                                               "usually 0 to 2. One number, or one per player.")]
GuiltArg = Annotated[float | list[float], Field(description="Dislike of getting more than the others (inequality aversion), "
                                                "0 to below 1. One number, or one per player.")]
RulesArg = Annotated[list[TraitRule] | None, Field(max_length=100, description="Situation-dependent exceptions to theta.")]

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                            openWorldHint=False)

mcp = MCPServer(
    name="interplay",
    version=__version__,
    instructions=(
        "Solvers for finite games, as payoff tables or trees: dominance with certificates, iterated "
        "elimination (all orders), Nash / correlated equilibria, Pareto trade-offs, bargaining, "
        "cooperative/spiteful/fairness-minded traits (known or private), repeated games, game trees with an order of moves (which threats are real), payoff-uncertainty sensitivity and learning dynamics. Pass games as GameSpec "
        "objects; payoffs may be [low, high] intervals. Results carry certificates "
        "(dominating mixtures, belief witnesses, equilibrium gaps) that can be checked."
    ),
)


# ----------------------------------------------------------------- helpers
def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {(" & ".join(map(str, k)) if isinstance(k, tuple) else str(k)): _jsonable(v)
                for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return tidy(f)
    if isinstance(o, D.Reduction):
        return {"survivors": o.survivors, "solved": o.solved,
                "rounds": [[_jsonable(c.to_dict()) for c in r] for r in o.rounds]}
    return o


def _game(obj: Any):
    if isinstance(obj, str):
        if obj not in library.ALL:
            raise ToolError(f"unknown library game {obj!r}; available: {sorted(library.ALL)}")
        g, ordinal = library.ALL[obj](), False
    else:
        try:
            g, ordinal = load_game(obj)
        except SpecError as e:
            raise ToolError(f"invalid game: {e}") from None
    if g.n > MAX_PLAYERS:
        raise ToolError(f"at most {MAX_PLAYERS} players supported, got {g.n}")
    if max(g.shape) > MAX_STRATEGIES:
        raise ToolError(f"at most {MAX_STRATEGIES} strategies per player supported")
    if int(np.prod(g.shape)) > MAX_CELLS:
        raise ToolError(f"game has {int(np.prod(g.shape))} pure profiles; limit is {MAX_CELLS}")
    return g, ordinal


def _player(g, p) -> int:
    if isinstance(p, bool):
        raise ToolError("player must be a name or an index")
    if isinstance(p, int):
        if not 0 <= p < g.n:
            raise ToolError(f"player index {p} out of range 0..{g.n - 1}")
        return p
    if p not in g.players:
        raise ToolError(f"unknown player {p!r}; players are {g.players}")
    return g.players.index(p)


def _strategy(g, i: int, s) -> int:
    if isinstance(s, bool):
        raise ToolError("strategy must be a name or an index")
    if isinstance(s, int):
        if not 0 <= s < g.shape[i]:
            raise ToolError(f"strategy index {s} out of range for {g.players[i]}")
        return s
    if s not in g.strategies[i]:
        raise ToolError(f"{g.players[i]} has no strategy {s!r}; strategies are {g.strategies[i]}")
    return g.strategies[i].index(s)


def _no_ordinal(ordinal: bool, what: str):
    if ordinal:
        raise ToolError(f"{what} depends on payoff magnitudes; this game is declared ordinal "
                        "(scale='ordinal'), so only pure-strategy dominance and pure Nash apply")


# ------------------------------------------------------------------- tools
@mcp.tool(annotations=READ_ONLY)
def analyze_game(game: GameArg, format: Literal["json", "markdown"] = "json") -> dict[str, Any]:
    """Full analysis: iterated strict and weak dominance (with certificates), every
    weak-elimination end state, pure/mixed Nash, max-welfare CE/CCE, Stackelberg,
    maxmin values, Pareto-optimal profiles, a per-strategy report, and (for
    interval payoffs) robust conclusions with the payoff questions that matter."""
    g, ordinal = _game(game)
    rep = analyze(g, graph_limit=5000, mixed_ne_limit=MAX_SUPPORT_ENUM)
    if ordinal:
        for k in ("iesds_mixed", "nash_2p", "nash_2p_note", "CE_max_welfare", "CCE_max_welfare",
                  "maxmin", "stackelberg_P1_leads", "strategy_report"):
            rep.pop(k, None)
        rep["note"] = "ordinal scale: only pure-strategy dominance and pure Nash are meaningful"
    if format == "markdown":
        if ordinal:
            raise ToolError("markdown output is not available for ordinal games; use format='json'")
        return {"markdown": to_markdown(rep)}
    return _jsonable(rep)


@mcp.tool(annotations=READ_ONLY)
def check_strategy(game: GameArg, player: PlayerArg, strategy: str | int) -> dict[str, Any]:
    """Is this strategy dominated? Returns a certificate (dominating pure or mixed
    strategy, margin, where it is tight) or, if undominated, a belief about the
    opponents under which it is a best response. `margin` > 0 means dominated by
    that much; <= 0 is the distance from being dominated."""
    g, ordinal = _game(game)
    i = _player(g, player)
    a = _strategy(g, i, strategy)
    for kind, by in (("strict", "pure"), ("strict", "mixed"), ("weak", "pure"), ("weak", "mixed")):
        if ordinal and by == "mixed":
            continue
        c = D.check_dominated(g, i, a, kind, by)
        if c:
            return _jsonable({"player": g.players[i], "strategy": g.label(i, a), "dominated": True,
                              "certificate": c.to_dict()})
    out = {"player": g.players[i], "strategy": g.label(i, a), "dominated": False}
    if not ordinal:
        w = D.best_response_witness(g, i, a)
        out.update(margin=D.dominance_margin(g, i, a),
                   best_response_to={" & ".join(k): v for k, v in w.belief.items()},
                   best_response_slack=w.slack)
    return _jsonable(out)


@mcp.tool(annotations=READ_ONLY)
def eliminate_dominated(game: GameArg, kind: Literal["strict", "weak"] = "strict",
                        by: Literal["pure", "mixed"] = "mixed", robust: bool = False) -> dict[str, Any]:
    """Iterated elimination, removing every dominated strategy of every player each
    round. kind='strict' is order-independent; kind='weak' is iterated admissibility
    (one canonical order, see elimination_orders for all). robust=True requires
    dominance for every payoff in the given intervals."""
    g, ordinal = _game(game)
    if ordinal and by == "mixed":
        _no_ordinal(True, "mixed-strategy dominance")
    return _jsonable(D.iterated_elimination(g, kind, by, robust=robust))


@mcp.tool(annotations=READ_ONLY)
def elimination_orders(game: GameArg, kind: Literal["strict", "weak"] = "weak",
                       by: Literal["pure", "mixed"] = "pure",
                       step: Literal["strategy", "player"] = "strategy",
                       max_states: Annotated[int, Field(ge=1, le=MAX_GRAPH_STATES)] = 5000) -> dict[str, Any]:
    """Explore every elimination order and list each distinct end state with one
    order that reaches it. step='strategy' removes one strategy per step;
    step='player' removes all of one player's dominated strategies per step.
    `truncated` = True means the search hit max_states and the list may be incomplete."""
    g, ordinal = _game(game)
    if ordinal and by == "mixed":
        _no_ordinal(True, "mixed-strategy dominance")
    return _jsonable(D.elimination_graph(g, kind, by, step=step, max_states=max_states).summary())


@mcp.tool(annotations=READ_ONLY)
def find_equilibria(game: GameArg) -> dict[str, Any]:
    """Pure Nash equilibria (any number of players) and, for 2-player games, all
    mixed equilibria found by support enumeration on the game left after strict
    elimination. Each mixed equilibrium reports its nash_gap (0 = exact)."""
    g, ordinal = _game(game)
    out: dict[str, Any] = {"pure_nash": [list(g.profile_label(p)) for p in E.pure_nash(g)]}
    if g.n == 2 and not ordinal:
        found = E.nash_2p(g, MAX_SUPPORT_ENUM)
        if found is None:
            out["mixed_nash_note"] = ("game left after strict elimination is too large for support enumeration "
                                      f"(limit m1+m2 <= {MAX_SUPPORT_ENUM})")
        else:
            eqs = []
            for x, y in found:
                eqs.append({g.players[0]: {g.label(0, a): float(x[a]) for a in np.flatnonzero(x > 1e-9)},
                            g.players[1]: {g.label(1, b): float(y[b]) for b in np.flatnonzero(y > 1e-9)},
                            "payoffs": dict(zip(g.players, g.expected_payoffs([x, y]).tolist())),
                            "nash_gap": E.nash_gap(g, [x, y])})
            out["nash"] = eqs
    elif g.n > 2:
        out["mixed_nash_note"] = "mixed equilibria for n > 2 players: use simulate_dynamics or CE"
    return _jsonable(out)


@mcp.tool(annotations=READ_ONLY)
def correlated_equilibrium(game: GameArg, kind: Literal["CE", "CCE"] = "CE",
                           objective: Literal["welfare", "egalitarian", "feasible"] = "welfare",
                           maximize: bool = True) -> dict[str, Any]:
    """Optimal correlated (CE) or coarse correlated (CCE) equilibrium by linear
    programming. objective: total welfare, egalitarian (max-min payoff), or any
    feasible point. maximize=False gives the worst one (price-of-anarchy bounds)."""
    g, ordinal = _game(game)
    _no_ordinal(ordinal, "correlated equilibrium")
    res = E.correlated_equilibrium(g, kind, objective, maximize=maximize)
    if res is None:
        raise ToolError("LP failed to find an equilibrium")
    mu, v = res
    return _jsonable({"kind": kind, "objective": objective, "maximize": maximize,
                      "distribution": {" , ".join(g.profile_label(p)): float(mu[p])
                                       for p in zip(*np.nonzero(mu > 1e-9))},
                      "payoffs": dict(zip(g.players, v.tolist())),
                      "gaps": E.joint_gaps(g, mu)})


@mcp.tool(name="pareto_tradeoff", annotations=READ_ONLY)
def pareto_tradeoff_tool(
    game: GameArg,
    alpha: Annotated[float, Field(ge=0, le=1, description="1 = best for player_a, 0 = best for player_b, 0.5 = balanced")] = 0.5,
    player_a: PlayerArg = 0,
    player_b: PlayerArg = 1,
    over: Literal["CE", "CCE", "nash", "pure"] = "CE",
    weights: Annotated[list[float] | None, Field(description="Optional: one non-negative weight per player; overrides alpha/player_a/player_b")] = None,
) -> dict[str, Any]:
    """Pick the Pareto-optimal outcome that favors player_a over player_b by alpha.
    `over` is the allowed set: correlated equilibria (CE), coarse correlated (CCE),
    Nash equilibria (nash), or all pure profiles (pure). Uses normalized weighted
    Chebyshev scalarization plus a Pareto-improvement stage; pareto_gap = 0 means
    the result was verified Pareto-optimal within the set."""
    g, ordinal = _game(game)
    if over != "pure":
        _no_ordinal(ordinal, f"trade-offs over {over}")
    a, b = _player(g, player_a), _player(g, player_b)
    try:
        return _jsonable(pareto_tradeoff(g, alpha, (a, b), over, weights))
    except ValueError as e:
        raise ToolError(str(e)) from None


@mcp.tool(name="pareto_frontier", annotations=READ_ONLY)
def pareto_frontier_tool(game: GameArg, player_a: PlayerArg = 0, player_b: PlayerArg = 1,
                         over: Literal["CE", "CCE", "nash", "pure"] = "CE") -> dict[str, Any]:
    """Pareto frontier of (player_a's payoff, player_b's payoff) over the allowed set,
    sorted by player_a's payoff. For CE/CCE these are the exact frontier vertices
    (points between consecutive vertices are also achievable)."""
    g, ordinal = _game(game)
    if over != "pure":
        _no_ordinal(ordinal, f"frontier over {over}")
    a, b = _player(g, player_a), _player(g, player_b)
    try:
        pts = pareto_frontier(g, (a, b), over)
    except ValueError as e:
        raise ToolError(str(e)) from None
    return _jsonable({"over": over, "players": [g.players[a], g.players[b]], "points": pts})


@mcp.tool(name="bargaining_solution", annotations=READ_ONLY)
def bargaining_solution_tool(
    game: GameArg,
    rule: Literal["nash", "kalai_smorodinsky", "egalitarian"] = "nash",
    alpha: Annotated[float, Field(ge=0, le=1, description="Bargaining power of player_a against player_b; 0.5 = symmetric")] = 0.5,
    player_a: PlayerArg = 0,
    player_b: PlayerArg = 1,
    over: Literal["CE", "CCE", "hull"] = "CE",
    weights: Annotated[list[float] | None, Field(description="Optional: one non-negative weight per player; overrides alpha/player_a/player_b. Use it for games with more than 2 players")] = None,
    disagreement: Annotated[list[float] | None, Field(description="Optional: each player's payoff if no agreement is reached; default is their maxmin value")] = None,
) -> dict[str, Any]:
    """Split the gains over a disagreement point by a bargaining rule: asymmetric
    Nash, Kalai-Smorodinsky (gains proportional to each player's best possible gain)
    or egalitarian (equal gains). `over` is the allowed set: correlated equilibria
    (CE), coarse correlated (CCE), or every lottery over pure profiles (hull, i.e.
    binding agreements). The result is Pareto-optimal within the set; for the Nash
    rule, optimality_gap = 0 certifies the maximum."""
    g, ordinal = _game(game)
    _no_ordinal(ordinal, "bargaining")
    a, b = _player(g, player_a), _player(g, player_b)
    try:
        return _jsonable(bargaining_solution(g, rule, alpha, (a, b), over, weights, disagreement))
    except ValueError as e:
        raise ToolError(str(e)) from None


def _rules(rules: list[TraitRule] | None) -> list[dict]:
    return [r.model_dump() for r in rules or []]


@mcp.tool(annotations=READ_ONLY)
def apply_traits(game: GameArg, theta: ThetaArg = 0.0, rules: RulesArg = None,
                 envy: EnvyArg = 0.0, guilt: GuiltArg = 0.0) -> dict[str, Any]:
    """Model cooperative, selfish, spiteful or fairness-minded players: each maximizes own
    payoff + theta * others' payoffs - envy * (how far behind) - guilt * (how far ahead). Returns the Nash equilibria with both the material
    `payoffs` players receive and the `adjusted_payoffs` they act on, plus
    `adjusted_game`, a GameSpec to pass to any other tool. `rules` make the trait
    depend on the outcome. Assumes payoffs are comparable between players."""
    g, ordinal = _game(game)
    _no_ordinal(ordinal, "applying traits")
    try:
        out = trait_equilibria(g, theta, _rules(rules), MAX_SUPPORT_ENUM, envy, guilt)
        out["adjusted_game"] = game_to_spec(_felt(g, theta, _rules(rules), envy, guilt))
    except ValueError as e:
        raise ToolError(str(e)) from None
    return _jsonable(out)


@mcp.tool(name="trait_sweep", annotations=READ_ONLY)
def trait_sweep_tool(
    game: GameArg,
    low: Annotated[float | None, Field(ge=-100, le=100, description="Default -1 for theta, 0 for envy and guilt")] = None,
    high: Annotated[float, Field(ge=-100, le=100)] = 1.0,
    vary: Annotated[list[str | int] | None, Field(description="Players whose trait moves; default all")] = None,
    toward: Annotated[list[str | int] | None, Field(description="Toward which players it moves; default all")] = None,
    theta: ThetaArg = 0.0,
    rules: RulesArg = None,
    envy: EnvyArg = 0.0,
    guilt: GuiltArg = 0.0,
    what: Annotated[Literal["theta", "envy", "guilt"], Field(description="Which trait moves")] = "theta",
) -> dict[str, Any]:
    """At which level of kindness, envy or guilt does behavior change? Moves the trait
    `what` from low to high and returns the exact thresholds, and between them the pure Nash
    equilibria and strictly dominant strategies. Everything else stays at
    `theta`, `envy` and `guilt`; `rules` always win for theta. Payoffs shown are material. Mixed equilibria are
    not tracked: use apply_traits at a given theta."""
    g, ordinal = _game(game)
    _no_ordinal(ordinal, "a trait sweep")
    try:
        return _jsonable(trait_sweep(g, low, high, theta, vary, toward, _rules(rules), envy, guilt, what))
    except ValueError as e:
        raise ToolError(str(e)) from None


def _private(game, types, prior=None):
    g, ordinal = _game(game)
    _no_ordinal(ordinal, "applying traits")
    if any(isinstance(t, list) and len(t) > MAX_TYPES for t in types):
        raise ToolError(f"at most {MAX_TYPES} types per player supported")
    plain = [[t.model_dump() for t in ts] if isinstance(ts, list) else ts.model_dump() for ts in types]
    return unknown_traits(g, plain, prior)


@mcp.tool(name="unknown_traits", annotations=READ_ONLY)
def unknown_traits_tool(
    game: GameArg, types: TypesArg,
    prior: Annotated[list[Any] | None, Field(description="Optional joint probabilities, nested by player, for "
                                             "correlated types; replaces each type's prob")] = None,
) -> dict[str, Any]:
    """Players know their own trait (cooperative, selfish, spiteful) but only the odds
    of the others'. Returns the Bayes-Nash equilibria: what each type of each player
    does, the material `payoff` it expects and the `adjusted_payoff` it acts on, and
    `gap` (0 = exact). Mixed equilibria for 2 players only."""
    try:
        return _jsonable(bayes_nash(_private(game, types, prior)))
    except ValueError as e:
        raise ToolError(str(e)) from None


@mcp.tool(name="belief_sweep", annotations=READ_ONLY)
def belief_sweep_tool(
    game: GameArg, types: TypesArg,
    type: Annotated[str, Field(description="Name of the type whose probability moves")],
    vary: Annotated[list[str | int] | None, Field(description="Players whose probability of that type moves; default all. "
                                                  "With more than 2 players, name one")] = None,
    low: Annotated[float, Field(ge=0, le=1)] = 0.0,
    high: Annotated[float, Field(ge=0, le=1)] = 1.0,
) -> dict[str, Any]:
    """How sure must players be that the other is, say, cooperative before behavior
    changes? Moves the probability of one type and returns the exact thresholds and
    the pure Bayes-Nash equilibria (each type's action) between them. Types must be
    independent. Mixed equilibria are not tracked: use unknown_traits."""
    try:
        return _jsonable(belief_sweep(_private(game, types), type, vary, low, high))
    except ValueError as e:
        raise ToolError(str(e)) from None


ProfileArg = Annotated[list[str | int], Field(description="One strategy per player, by name or index.")]
NamedStrategy = Literal["grim_trigger", "tit_for_tat", "win_stay_lose_shift", "always_target", "always_punishment"]


@mcp.tool(annotations=READ_ONLY)
def repeated_game(
    game: GameArg, profile: ProfileArg | None = None,
    payoffs: Annotated[list[float] | None, Field(description="Optional: average payoffs per player to test "
                                                 "against the folk theorem")] = None,
    top: Annotated[int, Field(ge=1, le=100)] = 20,
) -> dict[str, Any]:
    """If the game is repeated forever, how patient must players be to keep playing a
    profile? `sufficient` is the discount factor from which the threat of reverting to a
    stage Nash equilibrium works; below `necessary` nothing works (null = never).
    Without `profile`, ranks all pure profiles, easiest first. With `payoffs`, also
    says whether very patient players can sustain those averages."""
    g, ordinal = _game(game)
    _no_ordinal(ordinal, "discounting")
    try:
        rows = critical_discount(g, profile)
        out: dict[str, Any] = {"profiles": rows[:top], "n_profiles": len(rows)}
        if payoffs is not None:
            out["folk_theorem"] = folk_theorem(g, payoffs)
        return _jsonable(out)
    except ValueError as e:
        raise ToolError(str(e)) from None


@mcp.tool(name="repeated_strategies", annotations=READ_ONLY)
def repeated_strategies_tool(
    game: GameArg, target: ProfileArg,
    strategies: Annotated[NamedStrategy | list[NamedStrategy], Field(description="One for everybody, or one per player.")] = "grim_trigger",
    punishment: Annotated[list[str | int] | None, Field(description="Profile played as punishment; default: the "
                                                        "game's only pure Nash equilibrium")] = None,
    punish_rounds: Annotated[int | None, Field(ge=1, le=50, description="grim_trigger only: forgive after this "
                                               "many rounds; default never")] = None,
    delta: Annotated[float | None, Field(ge=0, lt=1, description="Patience (discount factor); omit to sweep it")] = None,
) -> dict[str, Any]:
    """Do tit-for-tat, grim trigger or similar strategies, aiming at `target`, form an
    equilibrium of the repeated game? Without `delta`: the exact patience
    thresholds, and any `isolated` patience at which more holds than on either side. With it: path of play, average payoffs, `nash` (no gain from deviating),
    `subgame_perfect` (threats are credible too) and, if not credible, where."""
    g, ordinal = _game(game)
    _no_ordinal(ordinal, "discounting")
    try:
        if delta is None:
            return _jsonable(patience_sweep(g, strategies, target, punishment, punish_rounds))
        return _jsonable(repeated_strategies(g, strategies, target, delta, punishment, punish_rounds))
    except ValueError as e:
        raise ToolError(str(e)) from None


@mcp.tool(name="learn_strategy", annotations=READ_ONLY)
def learn_strategy_tool(
    game: GameArg, player: PlayerArg, target: ProfileArg,
    history: Annotated[list[list[str | int]], Field(max_length=1000, description="Profiles played so far, oldest first")],
    candidates: Annotated[list[NamedStrategy] | None, Field(description="Strategies to consider; default all")] = None,
    prior: Annotated[list[float] | None, Field(description="Starting belief per candidate; default equal")] = None,
    punishment: Annotated[list[str | int] | None, Field(description="Profile played as punishment; default: the "
                                                        "game's only pure Nash equilibrium")] = None,
    noise: Annotated[float, Field(ge=0, lt=1, description="Chance that a move is a slip")] = 0.05,
) -> dict[str, Any]:
    """Judging by past moves, is this player using tit-for-tat, grim trigger, or
    something else? Bayesian beliefs over the candidate strategies after every round,
    and a forecast of the player's next move. Beliefs only compare the candidates: check
    `fit` first. If `none_fit` is true, random play explains the moves better than any
    candidate; say so. If a candidate fits but `slip_rate` is well above `noise`, try
    again with a higher `noise`."""
    g, _ = _game(game)
    try:
        return _jsonable(learn_strategy(g, _player(g, player), history, target,
                                        STRATEGIES if candidates is None else candidates, prior, punishment, noise))
    except ValueError as e:
        raise ToolError(str(e)) from None


@mcp.tool(name="best_reply", annotations=READ_ONLY)
def best_reply_tool(
    game: GameArg,
    player: Annotated[str | int, Field(description="The opponent whose strategy is uncertain (name or index)")],
    target: ProfileArg,
    delta: Annotated[float, Field(ge=0, lt=1, description="Your patience (discount factor)")],
    history: Annotated[list[list[str | int]], Field(max_length=1000, description="Profiles played so far, oldest first; may be empty")],
    candidates: Annotated[list[NamedStrategy] | None, Field(description="Strategies they may be using; default all")] = None,
    prior: Annotated[list[float] | None, Field(description="Starting belief per candidate; default equal")] = None,
    punishment: Annotated[list[str | int] | None, Field(description="Profile played as punishment; default: the "
                                                        "game's only pure Nash equilibrium")] = None,
    noise: Annotated[float, Field(ge=0, lt=1, description="Chance that a past move was a slip")] = 0.05,
) -> dict[str, Any]:
    """What to play next in a repeated 2-player game against someone whose strategy you
    can only guess from their past moves, and is it worth testing them? Returns the
    best move, the value of every move, what learning from play is worth, whether the
    best move is a test, and how the plan unfolds against each candidate. Assumes no
    slips from now on. If `fit.none_fit` is true, no candidate explains their moves and
    the advice should not be relied on."""
    g, ordinal = _game(game)
    _no_ordinal(ordinal, "discounting")
    try:
        return _jsonable(best_reply(g, _player(g, player), history, target, delta,
                                    STRATEGIES if candidates is None else candidates, prior, punishment, noise))
    except ValueError as e:
        raise ToolError(str(e)) from None


def _tree(obj):
    if isinstance(obj, str):
        if obj not in library.TREES:
            raise ToolError(f"unknown built-in tree {obj!r}; available: {sorted(library.TREES)}")
        return library.TREES[obj]()
    try:
        tree = load_tree(obj)
    except SpecError as e:
        raise ToolError(f"invalid tree: {e}") from None
    if tree.n > MAX_PLAYERS or len(tree.nodes) > MAX_TREE_NODES:
        raise ToolError(f"at most {MAX_PLAYERS} players and {MAX_TREE_NODES} nodes supported")
    return tree


@mcp.tool(annotations=READ_ONLY)
def analyze_tree(tree: TreeArg, format: Literal["json", "markdown"] = "json",
                 theta: ThetaArg = 0.0, envy: EnvyArg = 0.0, guilt: GuiltArg = 0.0) -> dict[str, Any]:
    """Start here for a game tree. Picks the solver that fits and says why, and returns its result
    with a `proof`: which deviations were ruled out and the `most` anybody could still gain. Adds
    empty threats, uncertain payoffs, play after mistakes and what a mediator could achieve, where
    they apply. `solvers` lists the question each of the other tree tools answers, and if it fits."""
    t = _tree(tree)
    try:
        rep = _analyze_tree(t.with_traits(theta, envy, guilt), max_rows=MAX_TREE_ROWS, rounds=1000)
    except (ValueError, RuntimeError) as e:
        raise ToolError(str(e)) from None
    return {"markdown": to_markdown(rep)} if format == "markdown" else _jsonable(rep)


@mcp.tool(annotations=READ_ONLY)
def solve_tree(tree: TreeArg, theta: ThetaArg = 0.0, envy: EnvyArg = 0.0, guilt: GuiltArg = 0.0,
               as_game: Annotated[bool, Field(description="Also return `game`, the payoff table as a GameSpec "
                                              "for the other tools")] = False) -> dict[str, Any]:
    """Use this when players move one after another, or see only part of what happened.
    Returns the subgame-perfect equilibria (nobody relies on a threat they would not
    carry out): the `plan` for every situation, the `outcomes` and expected `payoffs`.
    `empty_threats` lists what looks stable in the payoff table but is not believable,
    and why. Traits apply to the final payoffs. If payoffs are ranges, each equilibrium says
    whether it is `robust` (holds for every payoff in the ranges), and, if nothing is hidden,
    `possible_play` lists which moves can be best at all, which certainly are, and `questions`
    to ask the user about the payoffs that matter."""
    t = _tree(tree)
    try:
        t = t.with_traits(theta, envy, guilt)
        out = _report(t, max_rows=MAX_TREE_ROWS)
        if as_game:
            table = t.to_game()
            if table.U[..., 0].size > MAX_CELLS:
                raise ToolError(f"the payoff table has more than {MAX_CELLS} cells")
            out["game"] = game_to_spec(table)
    except ValueError as e:
        raise ToolError(str(e)) from None
    return _jsonable(out)


@mcp.tool(annotations=READ_ONLY)
def solve_zero_sum_tree(tree: TreeArg, theta: ThetaArg = 0.0, envy: EnvyArg = 0.0, guilt: GuiltArg = 0.0) -> dict[str, Any]:
    """Optimal play in a 2-player tree where one player wins what the other loses, such as
    poker, including bluffs. Faster and with a proof, where solve_tree also looks for other
    equilibria and empty threats. Returns the `value`
    each player can guarantee, one optimal `plan`, and `gap`, what the players could still
    gain by deviating (0 = exact). Not necessarily the best reaction to mistakes."""
    t = _tree(tree)
    try:
        return _jsonable(solve_zero_sum(t.with_traits(theta, envy, guilt)))
    except (ValueError, RuntimeError) as e:
        raise ToolError(str(e)) from None


@mcp.tool(annotations=READ_ONLY)
def learn_tree(tree: TreeArg, rounds: Annotated[int, Field(ge=1, le=5000)] = 2000,
               theta: ThetaArg = 0.0, envy: EnvyArg = 0.0, guilt: GuiltArg = 0.0) -> dict[str, Any]:
    """Approximate plans for trees that solve_tree refuses or leaves without an answer: big ones
    that are not zero-sum, or with three or more players and hidden moves. Learns by playing
    against itself (CFR). Always report `gap`, what all players together could still gain by
    deviating: near 0 means close to a Nash equilibrium. If it stays large, `joint` describes
    the play as a coarse correlated equilibrium instead."""
    t = _tree(tree)
    try:
        return _jsonable(cfr(t.with_traits(theta, envy, guilt), rounds))
    except ValueError as e:
        raise ToolError(str(e)) from None


@mcp.tool(annotations=READ_ONLY)
def trembling_hand(tree: TreeArg, slip: Annotated[float, Field(gt=0, lt=0.5)] = 0.001, own_slips: bool = True,
                   theta: ThetaArg = 0.0, envy: EnvyArg = 0.0, guilt: GuiltArg = 0.0) -> dict[str, Any]:
    """Good play even after mistakes, for 2 players: every action also happens by accident
    with probability `slip`, so plans must make sense in every situation. Use it when moves
    are hidden and solve_tree lists a plan that rests on a doubtful threat: empty threats do
    not survive here. The `plan` says what players mean to do; `worst_regret` near 0 is the
    proof for this slip; `notes` warn if the slip is too large for the plan to say much about
    play without mistakes. If it fails, try a larger slip. With `own_slips` false, players trust their own later
    moves and expect slips from the other player only (quasi-perfect equilibrium)."""
    t = _tree(tree)
    try:
        return _jsonable(_trembling(t.with_traits(theta, envy, guilt), slip, MAX_TREE_ROWS, own_slips))
    except ValueError as e:
        raise ToolError(str(e)) from None


@mcp.tool(annotations=READ_ONLY)
def mediate_tree(tree: TreeArg, objective: Literal["welfare", "egalitarian"] = "welfare",
                 rounds: Annotated[int | None, Field(ge=1, le=3000, description="Learn approximate advice instead, for trees "
                                                     "too large for the exact method; ignores `objective`")] = None,
                 theta: ThetaArg = 0.0, envy: EnvyArg = 0.0, guilt: GuiltArg = 0.0) -> dict[str, Any]:
    """What could a trusted mediator achieve in a game tree by giving each player private advice,
    move by move, that everybody wants to follow (extensive-form correlated equilibrium)? Returns
    the `advice` to draw from, the `payoffs`, and `gap`, the most anybody could gain by disobeying
    (0 = exact). Compare with solve_tree to see what a mediator is worth."""
    t = _tree(tree)
    try:
        t = t.with_traits(theta, envy, guilt)
        if rounds is not None:
            return _jsonable(learn_mediator(t, rounds))
        return _jsonable(mediator(t, objective))
    except (ValueError, RuntimeError) as e:
        raise ToolError(f"{e}" + ("" if rounds else " (give `rounds` to learn approximate advice)")) from None


@mcp.tool(name="tree_sweep", annotations=READ_ONLY)
def tree_sweep_tool(
    tree: TreeArg,
    what: Annotated[Literal["theta", "envy", "guilt"], Field(description="Which trait moves")] = "theta",
    low: Annotated[float | None, Field(ge=-100, le=100, description="Default -1 for theta, 0 for envy and guilt")] = None,
    high: Annotated[float, Field(ge=-100, le=100)] = 1.0,
    vary: Annotated[list[str | int] | None, Field(description="Players whose trait moves; default all")] = None,
    theta: float | list[float] = 0.0,
    envy: EnvyArg = 0.0,
    guilt: GuiltArg = 0.0,
) -> dict[str, Any]:
    """At which level of kindness, envy or guilt does play in a game tree change, for example
    when does a threat become real? Returns the exact thresholds, and the subgame-perfect
    equilibria between them. Only for trees in which nothing is hidden."""
    t = _tree(tree)
    try:
        return _jsonable(tree_sweep(t, what, low, high, theta, envy, guilt, vary))
    except ValueError as e:
        raise ToolError(str(e)) from None


@mcp.tool(annotations=READ_ONLY)
def payoff_sensitivity(game: GameArg, top: Annotated[int, Field(ge=1, le=50)] = 10) -> dict[str, Any]:
    """For games with [low, high] interval payoffs: which strict-dominance conclusions
    hold for every payoff in the intervals (robust) versus only at the midpoints,
    and the few uncertain payoffs that would settle the difference, as questions
    with thresholds. Returns empty targets for games without intervals."""
    g, ordinal = _game(game)
    _no_ordinal(ordinal, "sensitivity analysis")
    if not g.has_intervals:
        return {"has_intervals": False, "targets": [], "questions": [],
                "note": "no interval payoffs given; every conclusion is exact"}
    rv = robust_vs_nominal(g)
    t = elicitation_targets(g, top=top)
    return _jsonable({"has_intervals": True, "nominal_survivors": rv["nominal_survivors"],
                      "robust_survivors": rv["robust_survivors"], "targets": t,
                      "questions": questions(t)})


@mcp.tool(annotations=READ_ONLY)
def simulate_dynamics(
    game: GameArg,
    method: Literal["regret_matching", "swap_regret_matching", "fictitious_play", "replicator", "logit_qre"] = "regret_matching",
    iterations: Annotated[int, Field(ge=1, le=MAX_ITERS)] = 5000,
    lam: Annotated[float, Field(gt=0, le=1e4, description="logit_qre precision")] = 5.0,
) -> dict[str, Any]:
    """Run a learning dynamic (deterministic). Regret matching: empirical play
    approaches the CCE set; swap regret: the CE set; fictitious play converges to
    Nash in zero-sum/potential games; replicator removes dominated strategies;
    logit_qre returns the quantal response equilibrium at precision lam."""
    g, ordinal = _game(game)
    _no_ordinal(ordinal, "learning dynamics")

    def marg(xs):
        return {g.players[i]: {g.label(i, s): float(x[s]) for s in range(len(x))} for i, x in enumerate(xs)}

    if method == "logit_qre":
        xs = Dyn.logit_qre(g, lam, iters=iterations)
        return _jsonable({"method": method, "lam": lam, "strategy": marg(xs),
                          "nash_gap": E.nash_gap(g, xs)})
    if method in ("regret_matching", "swap_regret_matching"):
        r = Dyn.regret_matching(g, iterations, swap=method == "swap_regret_matching")
    elif method == "fictitious_play":
        r = Dyn.fictitious_play(g, iterations)
    else:
        r = Dyn.replicator(g, iterations)
    return _jsonable({"method": method, "iterations": iterations,
                      "average_strategy": marg(r.average), "last_strategy": marg(r.last),
                      "nash_gap_of_average": E.nash_gap(g, r.average),
                      "joint_gaps": E.joint_gaps(g, r.joint)})


@mcp.tool(annotations=READ_ONLY)
def list_library_games() -> dict[str, Any]:
    """Names and one-line descriptions of the built-in example games. Any name can
    be passed as `game` to the other tools."""
    return {name: (f.__doc__ or "").strip() for name, f in library.ALL.items()}


@mcp.tool(annotations=READ_ONLY)
def get_game_spec(game: GameArg) -> dict[str, Any]:
    """Return a game (e.g. a library game) as a GameSpec, to inspect or edit it."""
    g, _ = _game(game)
    return game_to_spec(g)


# --------------------------------------------------------------- resources
@mcp.resource("interplay://schema/game-spec", name="GameSpec JSON schema", mime_type="application/json")
def game_spec_schema() -> str:
    return resources.files("interplay").joinpath("game_spec.schema.json").read_text()


@mcp.resource("interplay://library/{name}", name="Library game", mime_type="application/json")
def library_game(name: str) -> str:
    if name not in library.ALL:
        raise ValueError(f"unknown library game {name!r}")
    return json.dumps(game_to_spec(library.ALL[name]()))


def main(argv=None):
    p = argparse.ArgumentParser(prog="interplay-mcp", description=__doc__.split("\n")[0])
    p.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    p.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default: localhost only)")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    if args.http:
        mcp.run("streamable-http", host=args.host, port=args.port)
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
