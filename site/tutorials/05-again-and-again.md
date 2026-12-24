# Meeting again and again

If you will meet tomorrow, today's betrayal has a price. Test tit-for-tat, and work out who you're facing.

Selfish players can cooperate too, if they meet again. What matters is **patience**, written δ (delta): how much tomorrow counts compared with today. You can also read it as the chance that there is a next round.

```python
import interplay as ip

pd = ip.library.prisoners_dilemma()
together = ["Cooperate", "Cooperate"]
need = ip.critical_discount(pd, together)[0]
print("Cooperation can last if patience is at least", need["sufficient"])
```

```output
Cooperation can last if patience is at least 0.5
```

## Is tit-for-tat any good?

*Tit-for-tat* starts nice and then copies the other's last move. *Grim trigger* cooperates until the first betrayal, then never again.

```python
for name in ("grim_trigger", "tit_for_tat"):
    for s in ip.patience_sweep(pd, name, together)["segments"]:
        print(f"{name:13} δ {s['from']:.2f}–{s['to']:.2f}  stable: {s['nash']!s:5}  threat credible: {s['subgame_perfect']}")
```

```output
grim_trigger  δ 0.00–0.50  stable: False  threat credible: False
grim_trigger  δ 0.50–0.99  stable: True   threat credible: True
tit_for_tat   δ 0.00–0.67  stable: False  threat credible: False
tit_for_tat   δ 0.67–0.99  stable: True   threat credible: False
```

Tit-for-tat is stable among patient players, but its threat isn't credible: after a betrayal, hitting back starts an endless feud, and forgiving would pay more.

## Who am I playing against?

You have played four rounds. What strategy is the other player using?

```python
history = [["Cooperate", "Cooperate"],
           ["Defect",    "Cooperate"],     # you tried your luck
           ["Cooperate", "Defect"],        # they hit back
           ["Cooperate", "Cooperate"]]     # and forgave you
beliefs = ip.learn_strategy(pd, "Col", history, together)["beliefs"]
for name, p in beliefs.items():
    print(f"{p:6.1%}  {name}")
```

```output
  4.5%  grim_trigger
 86.4%  tit_for_tat
  4.5%  win_stay_lose_shift
  4.5%  always_target
  0.0%  always_punishment
```

## What should I do now?

`best_reply` weighs today's payoff, their reaction, and what you'd learn from it:

```python
two = ["tit_for_tat", "always_target"]            # a copycat, or someone who always cooperates
r = ip.best_reply(pd, "Col", [], together, delta=0.9, candidates=two, prior=[0.9, 0.1])
print("best move:", r["best_move"], "| is it a test?", r["is_test"])
print("if they are a copycat:   ", r["plan"]["tit_for_tat"]["start"], "then", r["plan"]["tit_for_tat"]["cycle"])
print("if they always cooperate:", r["plan"]["always_target"]["start"], "then", r["plan"]["always_target"]["cycle"])
```

```output
best move: Defect | is it a test? True
if they are a copycat:    [['Defect', 'Cooperate'], ['Cooperate', 'Defect']] then [['Cooperate', 'Cooperate']]
if they always cooperate: [['Defect', 'Cooperate'], ['Cooperate', 'Cooperate']] then [['Defect', 'Cooperate']]
```

One small betrayal is worth it here, because the reaction tells you who they are. Against a possible *grim trigger* the same test would be a costly mistake.

Play it yourself against a hidden opponent in the [detective experiment](../experiments.html#detective).

## Try it

- Replace `"tit_for_tat"` with `"grim_trigger"` in the last cell (three places). Is testing still worth it?
- In the history, delete the last round. What changes?
