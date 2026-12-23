# gamelab

Game theory for finite normal-form games, where every conclusion comes with a certificate
you can check: the dominating mixture and its margin, the belief that makes a strategy a
best response, the equilibrium gap.

| area | what you get |
|---|---|
| **Dominance** | strict / weak, by pure or **mixed** strategies, with a margin (how much payoff noise the conclusion survives) and belief witnesses for undominated strategies |
| **Iterated elimination** | strict elimination (order-independent), iterated admissibility, and the graph of **every** weak-elimination order with all of its distinct end states |
| **Equilibria** | pure Nash (n players), all mixed Nash of 2-player games by support enumeration, correlated / coarse correlated equilibria by LP, Stackelberg commitment, maxmin |
| **Pareto trade-offs** | `pareto_tradeoff(game, alpha)`: the outcome that favours player a (α→1) or player b (α→0) and stays on the Pareto frontier, over CE, CCE, Nash or pure profiles; plus the exact frontier |
| **Payoff uncertainty** | payoffs as `[low, high]` intervals: which conclusions are robust, and the few payoffs worth pinning down to settle the rest |
| **Learning dynamics** | regret matching (→ CCE), swap regret (→ CE), fictitious play, replicator, logit QRE |
| **MCP server** | all of the above as read-only tools for any MCP client |

## Install

```bash
pip install -e .            # core: numpy + scipy, Python >= 3.10
pip install -e ".[mcp]"     # + MCP server (Python >= 3.11)
pip install -e ".[dev]"     # + tests
pytest -q
```

## Command line

```bash
gamelab demo list                                        # built-in example games
gamelab demo chicken                                     # full report
gamelab analyze examples/price_war_spec.json             # interval payoffs -> robust conclusions
gamelab eliminate examples/legacy_4x4.json               # every weak-elimination end state
gamelab eliminate examples/legacy_4x4.json --strict      # IESDS with mixed dominators
gamelab tradeoff examples/price_war_spec.json --alpha 0.8 --over CE
gamelab tradeoff examples/price_war_spec.json --frontier --over CE
```

## Python

```python
import gamelab as gl

g = gl.library.chicken()
gl.iterated_elimination(g, "strict", "mixed").survivors
gl.correlated_equilibrium(g, "CE", "welfare")            # 10.5 total, beats every Nash equilibrium
gl.pareto_tradeoff(g, alpha=0.75, over="CE")["payoffs"]  # {'P1': 5.97, 'P2': 3.91}, Pareto-optimal
gl.pareto_frontier(g, over="CE")                         # (2,7) - (5.25,5.25) - (7,2)
print(gl.to_markdown(gl.analyze(g)))
```

## Game formats

A **GameSpec** (`gamelab/game_spec.schema.json`) names everything:

```json
{"players": ["Café A", "Café B"],
 "strategies": [["Premium", "Discount"], ["Premium", "Discount"]],
 "outcomes": [{"profile": ["Premium", "Premium"],  "payoffs": [6, 6]},
              {"profile": ["Premium", "Discount"], "payoffs": [2, [6.5, 7.5]]}, "..."]}
```

The compact form `{"payoffs": tensor}`, with shape `(m_1, ..., m_n, n)`, and
`{"bimatrix": [A, B]}` are also accepted. So is a bare nested list.

## MCP server

```bash
gamelab-mcp                       # stdio
gamelab-mcp --http --port 8000    # streamable HTTP at http://127.0.0.1:8000/mcp
claude mcp add gamelab -- "$(which gamelab-mcp)"   # register with Claude Code
```

Tools: `analyze_game`, `check_strategy`, `eliminate_dominated`, `elimination_orders`,
`find_equilibria`, `correlated_equilibrium`, `pareto_tradeoff`, `pareto_frontier`,
`payoff_sensitivity`, `simulate_dynamics`, `list_library_games`, `get_game_spec`.
Resources: `gamelab://schema/game-spec`, `gamelab://library/{name}`.
Every tool takes `game` as a GameSpec, a compact tensor, or a library game name.

## The organising idea

For player *i*, `D_i[a→b](s₋ᵢ) = u_i(b,s₋ᵢ) − u_i(a,s₋ᵢ)` is the gain from switching from *a* to *b*.
Dominance, never-best-response, CE, CCE and Nash are all linear (Nash: bilinear) conditions
on this one tensor, with different quantifiers. Regret-learning dynamics are the online version
of the same conditions. See `gamelab/deviation.py`.
