# interplay

Game theory is the study of decisions that depend on each other: the best choice for each
player depends on what the others choose. `interplay` solves finite games, as payoff tables or trees, and
every conclusion comes with a certificate you can check: the dominating mixture and its
margin, the belief that makes a strategy a best response, the equilibrium gap.

**[Try it in your browser](https://yamaceay.github.io/interplay/)**: short
[tutorials](https://yamaceay.github.io/interplay/tutorials.html),
[experiments](https://yamaceay.github.io/interplay/experiments.html) and a
[playground](https://yamaceay.github.io/interplay/playground.html) for your own game.

| area | what you get |
|---|---|
| **Dominance** | strict / weak, by pure or **mixed** strategies, with a margin (how much payoff noise the conclusion survives) and belief witnesses for undominated strategies |
| **Iterated elimination** | strict elimination (order-independent), iterated admissibility, and the graph of **every** weak-elimination order with all of its distinct end states |
| **Equilibria** | pure Nash (n players), all mixed Nash of 2-player games by support enumeration, correlated / coarse correlated equilibria by LP, Stackelberg commitment, maxmin |
| **Pareto trade-offs** | `pareto_tradeoff(game, alpha)`: the outcome that favors player a (α→1) or player b (α→0) and stays on the Pareto frontier, over CE, CCE, Nash or pure profiles; plus the exact frontier |
| **Bargaining** | `bargaining_solution(game, rule, alpha)`: asymmetric Nash, Kalai–Smorodinsky or egalitarian split of the gains over a disagreement point, over CE, CCE or all lotteries (`hull`), with an optimality certificate for the Nash rule |
| **Traits** | cooperative, selfish or spiteful players: each values own payoff + θ × others' payoffs, with θ per pair and per situation, minus envy and guilt over unequal outcomes; `trait_sweep` finds the exact point where behavior changes |
| **Unknown traits** | players know their own trait but only the odds of the others': Bayes–Nash equilibria by type, and `belief_sweep` for the exact probability at which behavior changes; correlated types supported |
| **Repeated games** | how patient players must be to sustain a profile (`critical_discount`), whether tit-for-tat, grim trigger etc. are equilibria with credible threats, folk-theorem checks, `learn_strategy`: which strategy is the other player using?, and `best_reply`: what to do about it, and whether testing them is worth it |
| **Game trees** | who moves when, with luck, hidden moves and uncertain payoffs: which plans hold up, which threats are empty, and what mistakes, traits or a mediator change. `analyze(tree)` picks the solver; see [Game trees](#which-solver-for-which-tree) |
| **Payoff uncertainty** | payoffs as `[low, high]` intervals: which conclusions are robust, and the few payoffs worth pinning down to settle the rest |
| **Learning dynamics** | regret matching (→ CCE), swap regret (→ CE), fictitious play, replicator, logit QRE |
| **MCP server** | all of the above as read-only tools for any MCP client |

## Install

```bash
pip install interplay            # core: numpy + scipy, Python >= 3.10
pip install "interplay[mcp]"     # + MCP server (Python >= 3.11)
```

To work on it, clone the repo and run `uv run pytest -q`: [uv](https://docs.astral.sh/uv/) (0.6 or newer) sets
everything up from `uv.lock`. Without uv: `pip install -e . --group dev` (pip 25.1 or newer), then `pytest -q`.
What changed between versions: [CHANGELOG.md](https://github.com/yamaceay/interplay/blob/master/CHANGELOG.md).

## Command line

```bash
interplay demo list                                        # built-in example games
interplay demo chicken                                     # full report
interplay analyze examples/price_war_spec.json             # interval payoffs -> robust conclusions
interplay eliminate examples/legacy_4x4.json               # every weak-elimination end state
interplay eliminate examples/legacy_4x4.json --strict      # IESDS with mixed dominators
interplay tradeoff examples/price_war_spec.json --alpha 0.8 --over CE
interplay tradeoff examples/price_war_spec.json --frontier --over CE
interplay bargain examples/price_war_spec.json --rule nash --alpha 0.6 --over hull
interplay traits examples/price_war_spec.json --sweep -1 1   # at which θ does behavior change?
interplay traits examples/price_war_spec.json --sweep 0 1 --what guilt
interplay beliefs examples/price_war_spec.json \
  --types '[{"name": "kind", "theta": 0.5}, {"name": "selfish", "theta": 0}]'
interplay repeat examples/price_war_spec.json --target Premium Premium
interplay repeat examples/price_war_spec.json --target Premium Premium --strategies tit_for_tat
interplay reply examples/price_war_spec.json --target Premium Premium --delta 0.8 \
  --history '[["Discount", "Premium"], ["Premium", "Discount"]]'
interplay analyze tree.json                                  # a game tree: picks the solver and explains
interplay demo kuhn                                          # the same for a built-in tree
interplay tree ultimatum --sweep 0 1 --what envy             # when does the threat to refuse become real?
interplay tree leduc --zero-sum                              # optimal play in a small poker game
interplay tree kuhn --slip 0.001                             # ... that also makes sense after mistakes
```

## Python

```python
import interplay as ip

g = ip.library.chicken()
ip.iterated_elimination(g, "strict", "mixed").survivors
ip.correlated_equilibrium(g, "CE", "welfare")            # 10.5 total, beats every Nash equilibrium
ip.pareto_tradeoff(g, alpha=0.75, over="CE")["payoffs"]  # {'P1': 5.97, 'P2': 3.91}, Pareto-optimal
ip.pareto_frontier(g, over="CE")                         # (2,7) - (5.25,5.25) - (7,2)
ip.bargaining_solution(g, "nash", alpha=0.9, over="hull")["payoffs"]  # {'P1': 6.5, 'P2': 4.0}
print(ip.to_markdown(ip.analyze(g)))
```

### Cooperative and competitive traits

```python
pd = ip.library.prisoners_dilemma()
ip.trait_sweep(pd, 0, 1)["thresholds"]        # [0.25, 0.667]: defect | one of each | cooperate

# generous, unless the other one defects: mutual cooperation and mutual defection are both stable
rules = [{"player": "Row", "when": {"Col": "Defect"}, "theta": 0},
         {"player": "Col", "when": {"Row": "Defect"}, "theta": 0}]
ip.trait_equilibria(pd, theta=0.8, rules=rules)["pure_nash"]
ip.analyze(ip.with_traits(pd, 0.8, rules))    # an ordinary Game: every solver works on it
```

Players can also dislike unequal outcomes (inequality aversion): `envy` when they get less, `guilt` when they get more.

```python
ip.trait_sweep(ip.library.ultimatum(), what="envy")["thresholds"]   # [0.333]: above it, a greedy offer is refused
ip.trait_equilibria(pd, guilt=0.5)["pure_nash"]                     # cooperating is stable, but so is defecting
```

θ > 0 is cooperative, 0 selfish, < 0 spiteful. It weighs one player's payoffs against another's,
so payoffs must be in comparable units.

If traits are private, each player acts on the odds:

```python
def types(other):
    return [{"name": "fair", "theta": 0.8, "prob": 0.5, "rules": [{"when": {other: "Defect"}, "theta": 0}]},
            {"name": "selfish", "theta": 0, "prob": 0.5}]

bg = ip.unknown_traits(pd, [types("Col"), types("Row")])
ip.belief_sweep(bg, "fair")["thresholds"]     # [0.714]: below 5/7, even fair players defect
ip.bayes_nash(bg)["pure"]                     # what each type does, and what it expects
```

### Playing again and again

```python
coop = ["Cooperate", "Cooperate"]
ip.critical_discount(pd, coop)[0]["sufficient"]                     # 0.5: how patient they must be
ip.patience_sweep(pd, "tit_for_tat", coop)["thresholds"]            # [0.667]
ip.repeated_strategies(pd, "tit_for_tat", coop, delta=0.8)          # nash, but not subgame_perfect

history = [["Cooperate", "Cooperate"], ["Defect", "Cooperate"], ["Cooperate", "Defect"], coop]
ip.learn_strategy(pd, "Col", history, coop)["beliefs"]              # 86% tit-for-tat
ip.learn_strategy(pd, "Col", history, coop)["fit"]                  # none_fit: True if random play explains the moves better
```

Knowing who you probably face, what should you play?

```python
r = ip.best_reply(pd, "Col", [], coop, delta=0.9,
                  candidates=["tit_for_tat", "always_target"], prior=[0.9, 0.1])
r["best_move"], r["is_test"]        # ('Defect', True): provoke them once to see if they retaliate
r["plan"]["tit_for_tat"]            # if they do: make peace, then cooperate forever
```

With the companion package [bayesq](https://github.com/yamaceay/bayes) (Python 3.12+), the same belief
can be explained round by round:

```python
from bayesq import BayesNet
spec, evidence = ip.strategy_network(pd, "Col", history, coop)
print(BayesNet(spec).explain("Strategy=tit_for_tat", evidence))
```

### Who moves first

```python
offer = ip.load_tree({"players": ["Proposer", "Responder"],
    "root": {"player": "Proposer", "actions": {
        "Fair": {"payoffs": [5, 5]},
        "Greedy": {"player": "Responder", "actions": {"Accept": {"payoffs": [8, 2]}, "Refuse": {"payoffs": [0, 0]}}}}}})

ip.subgame_perfect(offer)["equilibria"][0]["payoffs"]     # {'Proposer': 8, 'Responder': 2}
ip.empty_threats(offer)[0]["weak_point"]                  # "Refuse" is a bluff: Accept is worth 2 more
ip.tree_sweep(offer, "envy")["thresholds"]                # [0.333]: above it, the threat is real
offer.to_game()                                           # the payoff table, for every other solver

ip.solve_zero_sum(ip.library.kuhn_tree())["value"]        # {'Ann': -0.056, 'Bob': 0.056}: 1/18 per hand
```

Trees can have chance moves, and decisions a player can't tell apart share an `info` name; see
`ip.library.poker_tree()`. All mixed equilibria are searched where at most two players
choose without seeing each other's moves and the part is small; in larger ones, at least one is found. Players must have perfect recall. Subgame perfection says
nothing about threats inside a part that hidden moves hold together; `trembling_hand` rules those out for two players.

If the two payoffs always add up to the same number, `solve_zero_sum` uses the sequence form, which grows with the
tree and not with the number of plans. It returns one optimal plan, not all of them.
`subgame_perfect` uses the same method for zero-sum parts that are too large to list completely, also inside other games.
If such a part is not zero-sum, Lemke's algorithm finds at least one equilibrium, e.g. in `ip.library.kuhn_tree(house=0.05)`,
where the house keeps 5% of every pot.

```python
ip.trembling_hand(ip.library.kuhn_tree())                    # good play even after mistakes, in every situation
ip.trembling_hand(ip.library.kuhn_tree(), own_slips=False)   # ... by players who don't fear their own later mistakes
big = ip.library.leduc_tree(house=0.05, ranks=6)             # too big for exact methods, and not zero-sum
ip.cfr(big, rounds=500)["proof"]["most"]                     # the most a player could still gain
```

Not sure about a payoff? Give a range, `[low, high]`. Each equilibrium then says if it is `robust`, and `possible_play`
shows what can happen at all:

```python
market = ip.load_tree({"players": ["New", "Old"], "root": {"player": "New", "actions": {
    "stay out": {"payoffs": [0, 10]},
    "enter": {"player": "Old", "actions": {"share": {"payoffs": [4, [1, 6]]}, "fight": {"payoffs": [-3, 2]}}}}}})
ip.possible_play(market)["questions"]                        # "How good is 'share' for Old (after enter)? ..."
```

A mediator who gives everybody private advice, move by move, can sometimes do better than any Nash equilibrium:

```python
ip.mediator(market)["payoffs"]                               # the best advice that everybody wants to follow
ip.learn_mediator(ip.library.leduc_tree(house=0.05), rounds=200)["proof"]["most"]   # approximate advice for large trees
```

### Which solver for which tree?

`ip.analyze(tree)` decides that for you and says why (`print(ip.to_markdown(ip.analyze(tree)))`). To choose yourself:

| question | function | fits |
|---|---|---|
| What happens if nobody believes empty threats? | `subgame_perfect`, `empty_threats` | every tree without hidden moves; otherwise small or medium parts |
| What can each player guarantee? | `solve_zero_sum` | two players, one wins what the other loses; also large trees |
| What if somebody makes a mistake? | `trembling_hand` | two players; adds something if moves are hidden |
| What can happen if payoffs are uncertain? | `possible_play` | no hidden moves (`robust` in `subgame_perfect` works with them) |
| When do kindness, envy or guilt change play? | `tree_sweep` | no hidden moves |
| What could private advice achieve? | `mediator` | up to 20,000 joint plans |
| What is a good plan, roughly? | `cfr` | every tree, also very large ones |
| What is good advice, roughly? | `learn_mediator` | every tree, also very large ones |

### What a proof says

Every tree solver returns a `proof` with the same fields, computed by a separate pass through the tree:

```python
ip.solve_zero_sum(ip.library.kuhn_tree())["proof"]
# {"equilibrium": "Nash", "rules_out": "switching to any other plan at the start",
#  "could_gain": {"Ann": 0.0, "Bob": 0.0}, "most": 0.0, "share": 0.0, "exact": True}
```

`most` is the largest gain that any player has left, and `share` puts it in relation to the payoff range. (Subgame perfection
is checked one part at a time: 0 means nobody can gain at all, but gains in several parts could add up.) The kinds of
equilibrium differ only in which deviations they rule out:

| `equilibrium` | nobody gains by | from |
|---|---|---|
| Nash | switching to any other plan at the start | `solve_zero_sum`, `cfr` |
| subgame perfect | switching plans in any part that is a game of its own | `subgame_perfect` |
| extensive-form perfect | changing what to do in any situation, if everybody slips now and then | `trembling_hand` |
| quasi-perfect | the same, but without fearing their own later slips | `trembling_hand(own_slips=False)` |
| coarse correlated | ignoring the advice from the start | `cfr` (`joint`) |
| extensive-form correlated | following the advice up to any point, then doing anything else | `mediator`, `learn_mediator` |

## Game formats

A **GameSpec** (`interplay/game_spec.schema.json`) names everything:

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
interplay-mcp                       # stdio
interplay-mcp --http --port 8000    # streamable HTTP at http://127.0.0.1:8000/mcp
claude mcp add interplay -- "$(which interplay-mcp)"   # register with Claude Code
```

Tools: `analyze_game`, `check_strategy`, `eliminate_dominated`, `elimination_orders`,
`find_equilibria`, `correlated_equilibrium`, `pareto_tradeoff`, `pareto_frontier`,
`bargaining_solution`, `apply_traits`, `trait_sweep`, `unknown_traits`,
`belief_sweep`, `repeated_game`, `repeated_strategies`, `learn_strategy`, `best_reply`,
`analyze_tree`, `solve_tree`, `solve_zero_sum_tree`, `trembling_hand`, `learn_tree`, `mediate_tree`, `tree_sweep`, `payoff_sensitivity`, `simulate_dynamics`, `list_library_games`, `get_game_spec`.
Resources: `interplay://schema/game-spec`, `interplay://library/{name}`.
Every tool takes `game` as a GameSpec, a compact tensor, or a library game name; the seven tree tools take a `tree`.

## The organizing idea

For player *i*, `D_i[a→b](s₋ᵢ) = u_i(b,s₋ᵢ) − u_i(a,s₋ᵢ)` is the gain from switching from *a* to *b*.
Dominance, never-best-response, CE, CCE and Nash are all linear (Nash: bilinear) conditions
on this one tensor, with different quantifiers. Regret-learning dynamics are the online version
of the same conditions. The rest of the package changes the payoffs, not the idea:

- **Traits** add θ × others' payoffs, or subtract envy and guilt × the difference. The gains become `D + θ·D'`, linear in θ, so `trait_sweep` finds
  exactly where a condition starts or stops holding.
- **Private types** average the gains over beliefs, which is linear in a probability (`belief_sweep`).
- **Repeated games** add what happens next: `(1−δ)·D` plus δ × the change in continuation value.
  That is a polynomial condition in δ (`patience_sweep`).
- **Game trees** ask for the conditions again in every part that is a game of its own (`subgame_perfect`),
  or in every single situation (`trembling_hand`, and as regrets in `cfr`).
- **Mediators** ask for them after every piece of advice (`mediator`). For all of these, `proof` reports the largest gain that is left.
- **Interval payoffs** ask for the same conditions at the worst case of every gain.

See `interplay/deviation.py`.
