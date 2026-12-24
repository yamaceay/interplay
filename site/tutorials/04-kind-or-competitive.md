# Kind, selfish or spiteful

People care about each other, a little or a lot. How much is enough to end a price war?

So far everybody was selfish. Let's give players a trait, θ (theta):

> what I care about = my payoff + θ × your payoff

θ above 0 is kind, 0 is selfish, and below 0 is spiteful.

```python
import interplay as ip

pd = ip.library.prisoners_dilemma()
for theta in (0, 0.5, 0.8):
    print(theta, [e["profile"] for e in ip.trait_equilibria(pd, theta)["pure_nash"]])
```

```output
0 [['Defect', 'Defect']]
0.5 [['Cooperate', 'Defect'], ['Defect', 'Cooperate']]
0.8 [['Cooperate', 'Cooperate']]
```

## Where exactly does it change?

You don't have to guess values of θ. The turning points can be computed exactly:

```python
sweep = ip.trait_sweep(pd, 0, 1)
for s in sweep["segments"]:
    print(f"θ from {s['from']:.3f} to {s['to']:.3f}:", s["pure_nash"])
```

```output
θ from 0.000 to 0.250: [['Defect', 'Defect']]
θ from 0.250 to 0.667: [['Cooperate', 'Defect'], ['Defect', 'Cooperate']]
θ from 0.667 to 1.000: [['Cooperate', 'Cooperate']]
```

There are three different worlds: everybody defects, exactly one gives in, everybody cooperates.

## Kind, but not a doormat

Real kindness depends on the situation. These players are generous **unless the other one defects**:

```python
rules = [{"player": "Row", "when": {"Col": "Defect"}, "theta": 0},
         {"player": "Col", "when": {"Row": "Defect"}, "theta": 0}]
for e in ip.trait_equilibria(pd, 0.8, rules)["pure_nash"]:
    print(e["profile"], "pays", e["payoffs"])
```

```output
['Cooperate', 'Cooperate'] pays {'Row': 3.0, 'Col': 3.0}
['Defect', 'Defect'] pays {'Row': 1.0, 'Col': 1.0}
```

Now there are two stable outcomes. Which one happens is a matter of trust.

## Fair, not just kind

Some people don't want to give, they want things to be **even**. Two feelings do the work:

> what I care about = my payoff − envy × (how far I'm behind) − guilt × (how far I'm ahead)

The classic test: one person offers a split of 10, the other takes it or both get nothing. Would you accept 2 while the other keeps 8?

```python
offer = ip.library.ultimatum()
for s in ip.trait_sweep(offer, 0, 1, what="envy")["segments"]:
    print(f"envy from {s['from']:.2f} to {s['to']:.2f}:", s["pure_nash"])
```

```output
envy from 0.00 to 0.33: [['Fair', 'Reject greedy'], ['Greedy', 'Accept any']]
envy from 0.33 to 1.00: [['Fair', 'Reject greedy']]
```

Above ⅓, turning down the greedy offer feels better than accepting it, so only the fair split is left. Below ⅓ the refusal can still show up as stable, but it's a bluff: faced with a real greedy offer, the responder would rather take the 2. [Who moves first?](05b-who-moves-first.html) shows how to tell bluffs from real threats.

Guilt helps in the Prisoner's Dilemma too, but not in the same way as kindness:

```python
for s in ip.trait_sweep(pd, 0, 1, what="guilt")["segments"]:
    print(f"guilt from {s['from']:.2f} to {s['to']:.2f}:", s["pure_nash"])
```

```output
guilt from 0.00 to 0.40: [['Defect', 'Defect']]
guilt from 0.40 to 1.00: [['Cooperate', 'Cooperate'], ['Defect', 'Defect']]
```

Enough guilt makes cooperation stable, but defecting together **stays** stable: nobody is ahead there, so nobody feels guilty.

## How much trust?

Say you know that you are fair, but not whether the other one is. How sure must you be before cooperating makes sense?

```python
def types(other):
    return [{"name": "fair", "theta": 0.8, "rules": [{"when": {other: "Defect"}, "theta": 0}]},
            {"name": "selfish", "theta": 0}]

private = ip.unknown_traits(pd, [types("Col"), types("Row")])
print(f"Cooperation needs trust above {ip.belief_sweep(private, 'fair')['thresholds'][0]:.1%}")
```

```output
Cooperation needs trust above 71.4%
```

Below that, even two fair players end up defecting against each other.

Move the sliders yourself in the [kindness](../experiments.html#kindness) and [trust](../experiments.html#trust) experiments.

## Try it

- Make the fair players kinder (θ = 1.2). Does cooperation need more or less trust?
- What happens with spiteful players, `ip.trait_sweep(pd, -1, 0)`?
