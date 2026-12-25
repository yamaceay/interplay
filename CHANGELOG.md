# Changelog

## 0.12.1 (2026-12-25)

- `interplay analyze` and `interplay demo` print only the report for a tree, no longer the raw contents of the tree before it.

## 0.12.0 (2026-12-25)

- **Start with `analyze`:** it now takes game trees too. It picks the solver that fits, says why, and adds empty threats, uncertain payoffs, play after mistakes and what a mediator could achieve, where they apply. `interplay analyze tree.json`, `interplay demo kuhn`, and `analyze_tree` in the MCP server.
- **One kind of proof:** every tree solver returns a `proof` with the same fields: the kind of `equilibrium`, which deviations it `rules_out`, what each player `could_gain`, the `most` anybody could gain, its `share` of the payoff range, and whether it is `exact`. New for `subgame_perfect`, which had no numbers before.
- **Still there, to be removed in 1.0:** `gap`, `gap_share`, `worst_regret` and the top-level `could_gain` in the results of tree solvers; `gain` and `from` in the `weak_point` of trees (now `could_gain` and `at`); `favours` (now `favors`). Note that `gap` was the sum over all players in some solvers and the largest single gain in others; `most` is always the largest.

## 0.11.0 (2026-12-25)

- **Mediators in trees:** `mediator` finds the best a trusted mediator can do by giving players private advice, move by move, that everybody wants to follow (extensive-form correlated equilibrium). Exact, with luck, hidden moves and any number of players, for small trees.
- `learn_mediator` learns approximate advice for large trees. `gap`, the most anybody could gain by disobeying from some point on, is the proof and shrinks towards 0 in every game.
- `interplay tree --mediator` and `--learn-mediator` on the command line, `mediate_tree` in the MCP server.

## 0.10.0 (2026-12-25)

- **Uncertain payoffs in trees:** a payoff can be a range, `[low, high]`, as in tables. `subgame_perfect` then says for each equilibrium whether it is `robust`, that is, holds for every payoff in the ranges, and otherwise where it breaks first (`weak_point`). Works with hidden moves too.
- `possible_play` lists the moves that can be best for some payoffs in the ranges, those that are best for all of them, the outcomes that can happen, and which payoffs are worth finding out about (`questions`). For trees in which nothing is hidden; exact unless traits or a lot of luck are involved, and it says so.
- `interplay tree` and the MCP tool `solve_tree` show both. Other tree solvers use the midpoints and add a note.

## 0.9.0 (2026-12-25)

- **Trusting yourself:** `trembling_hand(tree, own_slips=False)` finds quasi-perfect equilibria: players expect mistakes from the other player, but not from themselves later on. By default they also fear their own, and may avoid a good move for that reason. `interplay tree --slip 0.001 --trust-own-moves` on the command line, `own_slips` in the MCP server. The result of `trembling_hand` now says which one it is.
- `trembling_hand` adds a note if `slip` is so large that the plan is not close to an equilibrium without mistakes. `gap_share` always shows the gap as a share of the payoff range.

## 0.8.0 (2026-12-25)

- **Big trees:** `cfr` learns approximate plans by playing a tree against itself (counterfactual regret minimisation), for any number of players. It is for trees that `subgame_perfect` can't solve: large ones that are not zero-sum, or with three or more players and hidden moves. `gap` says how good the plans are, and where they don't settle, `joint` describes the play as a coarse correlated equilibrium.
- **Play after mistakes:** `trembling_hand` finds plans for two players that make sense in every situation, also in those nobody should reach. Empty threats don't survive it, even behind hidden moves. `worst_regret` is the proof.
- `library.leduc_tree(ranks=...)` makes the deck bigger. Trees may have up to 200,000 nodes (before: 20,000).
- `interplay tree --learn` and `--slip` on the command line, `learn_tree` and `trembling_hand` in the MCP server.

## 0.7.0 (2026-12-25)

- **Large hidden parts that are not zero-sum:** where two players move in a part that is too large for its table, `subgame_perfect` now finds equilibria with Lemke's algorithm on the sequence form, instead of returning none: several in small parts, one in large ones. A separate best-answer pass checks it.
- `library.kuhn_tree(house=0.05)` and `leduc_tree(house=0.05)`: poker in which the house keeps a share of every pot.
- `solve_tree` and `interplay tree` solve each tree once instead of twice, and stop looking for more equilibria when it takes too long.

- `subgame_perfect` solves zero-sum parts of a tree that are too large for its table with the method of `solve_zero_sum`, also inside a game that is not zero-sum. Before, Kuhn poker gave an empty list and Leduc poker an error.
- Notes say more clearly when equilibria may be missing, for example because a third player may care which solution of such a part is played.

## 0.6.0 (2026-12-24)

- **Bigger zero-sum trees:** `solve_zero_sum` finds optimal play in two-player trees where one player wins what the other loses, using the sequence form. The size grows with the tree, not with the number of plans. `gap` proves how close to optimal the result is.
- Built-in trees: Kuhn poker and Leduc poker.
- `interplay tree --zero-sum` on the command line, `solve_zero_sum_tree` in the MCP server, and a new part in the lesson "Who moves first?".

## 0.5.0 (2026-12-24)

### New

- **Game trees:** `load_tree` describes who moves when, with chance moves and hidden information. `subgame_perfect` finds the equilibria without empty threats, `empty_threats` says which threats nobody should believe and why, and `tree_sweep` finds the exact kindness, envy or guilt at which play changes. `GameTree.to_game()` gives the payoff table for all other solvers.
- Built-in trees in `library.TREES`: ultimatum, market entry, centipede and one-card poker.
- `interplay tree` on the command line, `solve_tree` and `tree_sweep` in the MCP server, and a lesson and an experiment on the website.

### Changed

- `fit` in `learn_strategy` and `best_reply` no longer assumes that slips happen exactly at the rate `noise`: a tit-for-tat player who slips more often was too easily reported as "none fit". `none_fit` now means that random play is a better explanation than every candidate at any plausible slip rate. New: `slip_rate` and `random_play`.
- Guilt of 1 or more gives a warning, or a `note` in results: such players would rather destroy their lead than keep it.

## 0.4.0 (2026-12-24)

### New

- **Inequality aversion:** players can mind being behind (`envy`) or ahead (`guilt`), after Fehr and Schmidt. Works in `with_traits`, `trait_equilibria`, `trait_sweep` (`what="envy"` or `"guilt"`), private types, the command line, the MCP server and the website.
- `library.ultimatum`: a take-it-or-leave-it offer.

- `learn_strategy` and `best_reply` return `fit`: how many moves the closest candidate failed to predict, and whether slips can explain that. `none_fit` means no candidate matches, so the beliefs should be ignored. Before, somebody playing at random was confidently given one of the strategies.
- `patience_sweep` is exact: thresholds are roots of polynomials instead of grid search, so narrow windows are found. `isolated` lists single values of delta at which more holds than on either side.
- `unknown_traits` keeps `[low, high]` payoffs. `bayes_nash` says whether each pure equilibrium is `robust` to all of them, and `belief_sweep` gives the range of probabilities in which it is.

### Changed

- The command line, the MCP server and the website remove solver noise: 2, not 2.000000028. Python results are unchanged.
- `patience_sweep` has no `grid` argument any more.
- Documented: `alpha` in `pareto_tradeoff` is relative to the chosen set, so it is not comparable across sets.

## 0.3.0 (2026-12-24)

The first tagged release, and the first on PyPI: `pip install interplay`.

### New

- **Bargaining:** `bargaining_solution` splits the gains over a fallback point by the Nash, Kalai–Smorodinsky or egalitarian rule, with adjustable bargaining power.
- **Traits:** `with_traits`, `trait_equilibria` and `trait_sweep` for cooperative, selfish or spiteful players, including traits that depend on what the other player does. The sweep finds the exact point where behaviour changes.
- **Unknown traits:** `unknown_traits`, `bayes_nash` and `belief_sweep` for players who only know the odds of the others' traits.
- **Repeated games:** `critical_discount`, `folk_theorem`, `repeated_strategies` and `patience_sweep` show when tit-for-tat, grim trigger and others hold up, and whether their threats are believable.
- **Reading an opponent:** `learn_strategy` works out which strategy the other player uses, and `best_reply` says what to do about it, including when a test is worth its cost.
- **Command line:** `bargain`, `traits`, `beliefs`, `repeat` and `reply`.
- **MCP server:** 21 tools, covering everything above.
- **Website:** tutorials, experiments, a playground and a reference at https://yamaceay.github.io/interplay/, rebuilt on every push.
- `interplay.__version__`.

### Changed

- The licence is now MIT (it was GPL-3.0).

## 0.2.0 (never tagged)

- The package is called `interplay` (it was `gamelab`).
- `pareto_tradeoff` and `pareto_frontier`.
- Game files (`load_game`, `game_to_spec`) and an MCP server.
