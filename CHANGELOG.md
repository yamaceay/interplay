# Changelog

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
