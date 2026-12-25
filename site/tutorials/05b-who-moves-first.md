# Who moves first?

"If you do that, I'll make us both pay." Would they really? Draw who moves when, and empty threats give themselves away.

A payoff table treats everybody as if they chose at the same moment. Often one person moves first and the other **reacts**. That calls for a **tree**: each point says who chooses, and each action says what follows.

```python
import interplay as ip

offer = ip.load_tree({
    "players": ["Proposer", "Responder"],
    "root": {"player": "Proposer", "actions": {
        "Fair": {"payoffs": [5, 5]},
        "Greedy": {"player": "Responder", "actions": {
            "Accept": {"payoffs": [8, 2]},
            "Refuse": {"payoffs": [0, 0]}}}}}})

for e in ip.subgame_perfect(offer)["equilibria"]:
    print(e["plan"], e["payoffs"])
```

```output
{'Proposer': {'start': 'Greedy'}, 'Responder': {'after Greedy': 'Accept'}} {'Proposer': 8.0, 'Responder': 2.0}
```

To solve it, start at the end. After a greedy offer, a selfish responder prefers 2 to nothing. The proposer sees that coming, and is greedy.

## Empty threats

"I'll refuse a greedy offer!" would scare the proposer into being fair, *if they believed it*. As a table, that even counts as stable. The tree shows why it isn't believable:

```python
for t in ip.empty_threats(offer):
    w = t["weak_point"]
    print(t["profile"], f"- but {w['at']}, {w['player']} would rather {w['would_do']} (+{w['gain']:g})")
```

```output
['Fair', 'Refuse'] - but after Greedy, Responder would rather Accept (+2)
```

An outcome without empty threats is called **subgame perfect**: everybody would do what they say, everywhere in the tree.

## When the threat is real

Give the responder some envy, and refusing is no longer a bluff:

```python
for s in ip.tree_sweep(offer, "envy", vary=["Responder"])["segments"]:
    path = s["equilibria"][0]["outcomes"][0]["path"]
    print(f"envy {s['from']:.2f} to {s['to']:.2f}:", " > ".join(path))
```

```output
envy 0.00 to 0.33: Greedy > Accept
envy 0.33 to 1.00: Fair
```

Above ⅓ the proposer has to be fair. Envy costs the responder nothing here: because it makes the threat real, they get 5 instead of 2.

## Hidden cards

Sometimes you react without knowing everything. Decisions a player can't tell apart share the same `info` name. In one-card poker, Ann sees her card and may bet; Bob only sees the bet.

```python
poker = ip.library.poker_tree()
e = ip.subgame_perfect(poker)["equilibria"][0]
for who, plan in e["plan"].items():
    for where, choice in plan.items():
        text = choice if isinstance(choice, str) else {a: round(p, 2) for a, p in choice.items()}
        print(f"{who}, {where}: {text}")
print("Ann earns", round(e["payoffs"]["Ann"], 2), "per hand")
```

```output
Ann, after High card: Bet
Ann, after Low card: {'Check': 0.67, 'Bet': 0.33}
Bob, Ann bets: {'Call': 0.67, 'Fold': 0.33}
Ann earns 0.33 per hand
```

Ann bluffs with a third of her low cards. Never bluffing would tell Bob to fold every time she bets; always bluffing would tell him to call.

### Bigger games

In poker, one player wins what the other loses. Then `solve_zero_sum` finds optimal play even in trees with far too many plans for a payoff table. Here is Kuhn poker, with three cards (jack, queen, king) and one bet:

```python
kuhn = ip.solve_zero_sum(ip.library.kuhn_tree())
print("Ann earns", round(kuhn["value"]["Ann"], 4), "per hand")
bob = kuhn["plan"]["Bob"]
print("Bob bluffs with a jack:", round(bob["J after check"]["bet"], 2))
print("Bob calls with a queen:", round(bob["Q after bet"]["call"], 2))
```

```output
Ann earns -0.0556 per hand
Bob bluffs with a jack: 0.33
Bob calls with a queen: 0.33
```

Bob moves second, so he learns something from Ann's move before he has to act. Even against perfect play, that is worth 1/18 per hand. `ip.library.leduc_tree()` is a bigger version with two rounds of betting.

What if the house keeps 5% of every pot? Then the players no longer win exactly what the other loses, and `subgame_perfect` switches to another method by itself:

```python
e = ip.subgame_perfect(ip.library.kuhn_tree(house=0.05))["equilibria"][0]
print({who: round(x, 3) for who, x in e["payoffs"].items()})
print("Bob bluffs with a jack:", round(e["plan"]["Bob"]["J after check"]["bet"], 2))
```

```output
{'Ann': -0.11, 'Bob': -0.003}
Bob bluffs with a jack: 0.36
```

Now even Bob loses a little: only the house wins. And he bluffs *more*, because the cut makes it less attractive to call him.

### Threats behind hidden moves

Bob sees that Ann came in, but not whether she came in loudly or quietly. He threatens to fight. Fighting is worse for him in *both* cases, so it's a bluff. But he can't tell where he is, so this is not a game of its own, and `subgame_perfect` misses it:

```python
def bob(share, fight):
    return {"player": "Bob", "info": "Ann came in",
            "actions": {"share": {"payoffs": share}, "fight": {"payoffs": fight}}}

market = ip.load_tree({"players": ["Ann", "Bob"], "root": {"player": "Ann", "actions": {
    "stay out": {"payoffs": [2, 5]}, "loud": bob([3, 2], [0, 1]), "quiet": bob([4, 1], [0, 0])}}})

for e in ip.subgame_perfect(market)["equilibria"]:
    print("possible:  ", e["plan"])
for e in ip.trembling_hand(market)["equilibria"]:
    print("believable:", e["plan"])
```

```output
possible:   {'Ann': {'start': 'stay out'}, 'Bob': {'Ann came in': 'fight'}}
possible:   {'Ann': {'start': 'quiet'}, 'Bob': {'Ann came in': 'share'}}
possible:   {'Ann': {'start': 'stay out'}, 'Bob': {'Ann came in': {'share': 0.5, 'fight': 0.5}}}
believable: {'Ann': {'start': 'quiet'}, 'Bob': {'Ann came in': 'share'}}
```

`trembling_hand` lets everybody slip once in a while. Then Bob really does get to that point sometimes, and has to do what's best for him there.

Should players also fear their *own* later mistakes? Here Ann can take 1 for sure, or a risky path to 1.005 that needs one more good move from Ann:

```python
path = ip.load_tree({"players": ["Ann", "Bob"], "root": {"player": "Ann", "actions": {
    "safe": {"payoffs": [1, 0]},
    "risky": {"player": "Ann", "info": "last step", "actions": {
        "good": {"payoffs": [1.005, 0]}, "bad": {"payoffs": [0, 0]}}}}}})

for own_slips in (True, False):
    plan = ip.trembling_hand(path, slip=0.01, own_slips=own_slips)["equilibria"][0]["plan"]
    print("fears own mistakes:" if own_slips else "trusts own moves:  ", plan["Ann"]["start"])
```

```output
fears own mistakes: safe
trusts own moves:   risky
```

Both are reasonable. The first is called *extensive-form perfect*, the second *quasi-perfect*.

### When you don't know the payoffs exactly

Often you can only guess what an outcome is worth to somebody. Then write a range. Here the old firm gets something between 1 and 6 if it shares the market:

```python
def market(share):
    return ip.load_tree({"players": ["New", "Old"], "root": {"player": "New", "actions": {
        "stay out": {"payoffs": [0, 10]},
        "enter": {"player": "Old", "actions": {
            "share": {"payoffs": [4, share]}, "fight": {"payoffs": [-3, 2]}}}}}})

for share in ([3, 6], [1, 6]):
    play = ip.possible_play(market(share))
    print(share, "settled" if play["settled"] else "open", play["moves"]["New"]["start"]["possible"])
print(play["questions"][-1])
```

```output
[3, 6] settled ['enter']
[1, 6] open ['stay out', 'enter']
How good is 'share' for Old (after enter)? Somewhere from 1 to 6. From 2 on it is certainly the best move. Below 2 it certainly isn't.
```

With 3 to 6, sharing is always better than fighting, so the exact number doesn't matter. With 1 to 6 it does, and `questions` tells you what to find out.

### Too big to solve exactly

`cfr` learns by playing a game against itself, thousands of times. It's an approximation, so look at the `proof`: the most a player could still gain by playing better.

```python
big = ip.library.leduc_tree(house=0.05)
for rounds in (10, 100, 1000):
    print(f"{rounds} rounds: at most {ip.cfr(big, rounds)['proof']['most']:.4f} to gain")
```

```output
10 rounds: at most 0.5655 to gain
100 rounds: at most 0.0151 to gain
1000 rounds: at most 0.0001 to gain
```

### A mediator with a secret code

A student knows whether they are good or bad. The professor only sees a signal, X or Y, that anybody can send. Hiring a good student is worth 10 to the professor, a bad one 0, and hiring nobody 6. As the signals mean nothing, nobody gets hired:

```python
def professor(signal, hired):
    return {"player": "Professor", "info": "sees " + signal,
            "actions": {"hire": {"payoffs": hired}, "reject": {"payoffs": [0, 6]}}}

def student(kind, hired):
    return {"prob": 0.5, "then": {"player": "Student", "info": kind,
                                  "actions": {s: professor(s, hired) for s in "XY"}}}

hiring = ip.load_tree({"players": ["Student", "Professor"], "root": {"chance": {
    "good": student("good", [4, 10]), "bad": student("bad", [6, 0])}}})

print("alone:        ", ip.subgame_perfect(hiring)["equilibria"][0]["payoffs"])
advice = ip.mediator(hiring)
print("with mediator:", {who: round(x, 2) for who, x in advice["payoffs"].items()})
```

```output
alone:         {'Student': 0.0, 'Professor': 6.0}
with mediator: {'Student': 4.0, 'Professor': 6.0}
```

The mediator secretly picks a code, X or Y, and tells the professor to hire whoever sends it. Good students are always told the code. Bad ones are told the wrong signal one time in three, and don't know it. So the code means something, and everybody does best by following the advice.

This is called an *extensive-form correlated equilibrium*. It sits strictly between two others. Here is the best that the professor can get in each:

```python
table = hiring.to_game()
for name, best in [
    ("told the whole plan at the start", ip.correlated_equilibrium(table, "CE", [0, 1])[1]),
    ("told move by move, by a mediator", ip.mediator(hiring, [0, 1])["payoffs"].values()),
    ("must accept before hearing it   ", ip.correlated_equilibrium(table, "CCE", [0, 1])[1]),
]:
    print(name, [round(float(x), 2) for x in best])
```

```output
told the whole plan at the start [0.0, 6.0]
told move by move, by a mediator [3.5, 6.5]
must accept before hearing it    [2.5, 7.5]
```

The less you know when you decide whether to obey, the fewer ways you have to cheat, and the more a mediator can achieve.

For large trees, `ip.learn_mediator` finds approximate advice.

### Which one do I need?

You don't have to know. `ip.analyze` looks at a tree, picks the solver that fits, and adds what else is worth knowing:

```python
report = ip.analyze(hiring)
print(report["solver"], "because", report["why"])
print(ip.to_markdown(report))
```

```output
subgame_perfect because moves are hidden, but every part that is a game of its own is small enough for exact methods
# Game tree: Student vs Professor  (4 situations, 8 ends; luck, hidden moves)

Solved with `subgame_perfect`: moves are hidden, but every part that is a game of its own is small enough for exact methods.

## Equilibria (6)
- **Student 0, Professor 6** (5 more with the same payoffs)
  - Student: good: X; bad: X
  - Professor: sees X: reject; sees Y: reject
  - proof (subgame perfect): nobody gains by switching plans in any part of the tree that is a game of its own

## If everybody slips now and then (each action with probability 0.001)
- **Student 0, Professor 6** (3 more with the same payoffs)
  - Student: good: Y; bad: Y
  - Professor: sees X: reject; sees Y: reject
  - proof (extensive-form perfect): nobody gains by changing what to do in any single situation, once there, if everybody slips now and then

## With a mediator
- Best total with private advice: Student 4, Professor 6
  - proof (extensive-form correlated): nobody gains by following the advice up to any point and then doing anything else

## Other questions, other solvers
- `solve_zero_sum` ✗ What can each player guarantee? (needs two players whose payoffs always add up to the same number)
- `trembling_hand` ✓ What if somebody makes a mistake? (also covers situations inside hidden parts)
- `cfr` ✓ What is a good plan, roughly? (fits every tree; but an exact method fits too)
- `possible_play` ✗ What can happen if payoffs are uncertain? (needs a tree in which nothing is hidden)
- `tree_sweep` ✗ At which level of kindness, envy or guilt does play change? (needs a tree in which nothing is hidden)
- `mediator` ✓ What could private advice achieve? (16 joint plans; the limit is 20000)
- `learn_mediator` ✓ What is advice that everybody wants to follow, roughly? (fits every tree; but mediator finds the best one)
```

Every result has a `proof` that says which ways of deviating were ruled out, and the most anybody could still gain.

**Try it:** `ip.library.entry_tree()` is a newcomer facing the threat of a price war. Is the threat empty?
