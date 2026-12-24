# Better together

A shared signal can beat every selfish equilibrium. And if you can make a deal, how do you split it?

Two drivers race towards each other. **Swerve** is safe, **Straight** wins if the other swerves, and two straights are a disaster. This is the game of *Chicken*, and it comes with the package.

```python
import interplay as ip

g = ip.library.chicken()
print(g)
for x, y in ip.support_enumeration(g):
    print("Nash equilibrium, total payoff", round(sum(g.expected_payoffs([x, y])), 2))
```

```output
P1 (rows) vs P2 (cols)
            Swerve   Straight 
Swerve       6,6       2,7    
Straight     7,2       0,0    
Nash equilibrium, total payoff 9.0
Nash equilibrium, total payoff 9.0
Nash equilibrium, total payoff 9.33
```

## A traffic light

Now imagine a trusted traffic light that privately tells each driver what to do. If obeying is best for each of them, given what the light tells them, that's a **correlated equilibrium**.

```python
light, payoffs = ip.correlated_equilibrium(g, "CE", "welfare")
for p in zip(*light.nonzero()):
    print(f"{light[p]:.0%}  {g.profile_label(p)}")
print("total payoff", round(payoffs.sum(), 2))
```

```output
50%  ('Swerve', 'Swerve')
25%  ('Swerve', 'Straight')
25%  ('Straight', 'Swerve')
total payoff 10.5
```

The light beats every Nash equilibrium, and nobody has a reason to disobey.

## Making a deal

If the two can sign a contract, they can agree on any mix of outcomes. How should they split the gains? The classic answer is the **Nash bargaining solution**: compare with what each gets if talks fail, and share the gains according to bargaining power.

```python
for power in (0.5, 0.8, 0.9, 0.95):
    deal = ip.bargaining_solution(g, "nash", alpha=power, over="hull")
    print(f"P1's power {power:.0%}:", {p: round(v, 2) for p, v in deal["payoffs"].items()})
```

```output
P1's power 50%: {'P1': 6.0, 'P2': 6.0}
P1's power 80%: {'P1': 6.0, 'P2': 6.0}
P1's power 90%: {'P1': 6.5, 'P2': 4.0}
P1's power 95%: {'P1': 6.75, 'P2': 3.0}
```

With equal power both get 6. Nothing changes until P1's power passes 80%: taking more is expensive, because every extra point for P1 costs P2 four.

You can see that shape in the [splitting experiment](../experiments.html#split).

## Try it

- Replace `ip.library.chicken()` with `ip.library.battle_of_sexes()`.
- Change `over="hull"` (contracts) to `over="CE"` (only a traffic light). What does being able to sign a contract add?
