# Your own game, your own tools

Write your game as a file, then use it from Python, the command line or an AI assistant.

## A game file

Games are plain JSON, so you can keep them next to your code and review changes. The [playground](../playground.html) can download this file for you.

```python
import json
import interplay as ip

spec = {
    "players": ["You", "Rival"],
    "strategies": [["Invest", "Wait"], ["Invest", "Wait"]],
    "outcomes": [
        {"profile": ["Invest", "Invest"], "payoffs": [-1, -1]},
        {"profile": ["Invest", "Wait"],   "payoffs": [5, 0]},
        {"profile": ["Wait", "Invest"],   "payoffs": [0, 5]},
        {"profile": ["Wait", "Wait"],     "payoffs": [1, 1]},
    ],
}
game, _ = ip.load_game(json.loads(json.dumps(spec)))
print(game)
```

```output
You (rows) vs Rival (cols)
         Invest   Wait  
Invest   -1,-1    5,0   
Wait      0,5     1,1
```

## Everything at once

`analyze` runs the whole toolbox, and `to_markdown` turns the result into a report you can paste somewhere:

```python
report = ip.to_markdown(ip.analyze(game))
print(report[:report.index("## ", 400)].strip())
```

```output
# Game: You vs Rival  (shape (2, 2))

## Iterated strict dominance (mixed dominators)
Nothing can be eliminated.

## Iterated admissibility (weak dominance, all at once)
Nothing can be eliminated.

## Order dependence of weak elimination
1 distinct end state(s) across all orders (1 reduced games explored).

## Equilibria
- Pure Nash: [('Invest', 'Wait'), ('Wait', 'Invest')]
- Nash: x={'Invest': 1.0}, y={'Wait': 1.0} → payoffs [5.0, 0.0]
- Nash: x={'Wait': 1.0}, y={'Invest': 1.0} → payoffs [0.0, 5.0]
- Nash: x={'Invest': 0.8, 'Wait': 0.2}, y={'Invest': 0.8, 'Wait': 0.2} → payoffs [0.2, 0.2]
- Stackelberg (You commits): {'Invest': 1.0} → follower plays Wait, leader gets 5
- Max-welfare CE: {'Invest , Wait': 1.0} → [5.0, 0.0]
- Max-welfare CCE: {'Invest , Wait': 1.0} → [5.0, 0.0]
- Security (maxmin) values: {'You': 0.0, 'Rival': 0.0}
- Pareto-optimal pure profiles: [('Invest', 'Wait'), ('Wait', 'Invest'), ('Wait', 'Wait')]
```

If you make a mistake in the file, the error says where:

```python
broken = json.loads(json.dumps(spec))
broken["outcomes"][1]["profile"][0] = "Invst"
try:
    ip.load_game(broken)
except ip.SpecError as e:
    print(e)
```

```output
outcomes[1]: You has no strategy 'Invst'
```

## On your computer

```sh
pip install git+https://github.com/yamaceay/interplay
interplay analyze game.json                            # the full report
interplay traits game.json --sweep -1 1                # kind or spiteful players
interplay repeat game.json --target Wait Wait          # what if you meet again?
```

## From an AI assistant

interplay has an MCP server, so an assistant such as Claude can solve games with real maths instead of guessing. It needs Python 3.11 or newer.

```sh
pip install "interplay[mcp] @ git+https://github.com/yamaceay/interplay"
claude mcp add interplay -- interplay-mcp
```

Then describe your situation in plain words: *"My rival and I can both invest or wait. Here is what each of us would earn… What should I do, and what if we face this every year?"*

See the [reference](../reference.html) for every function, command and tool.
