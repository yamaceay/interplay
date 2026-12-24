# When you don't know the numbers

Payoffs are guesses. Find out which conclusions survive, and which single number is worth checking.

In real life you rarely know that discounting earns "7". You might know it's somewhere between 6.5 and 7.5. interplay accepts ranges: write `[low, high]` instead of a number.

```python
import interplay as ip

spec = {
    "players": ["Ada", "Ben"],
    "strategies": [["Premium", "Discount"], ["Premium", "Discount"]],
    "outcomes": [
        {"profile": ["Premium", "Premium"],   "payoffs": [6, 6]},
        {"profile": ["Premium", "Discount"],  "payoffs": [[1, 4], 7]},
        {"profile": ["Discount", "Premium"],  "payoffs": [[6.5, 7.5], 2]},
        {"profile": ["Discount", "Discount"], "payoffs": [3, 3]},
    ],
}
game, _ = ip.load_game(spec)
```

Ada isn't sure how bad it is to stay premium while Ben discounts: anything from 1 to 4.

## What is certain?

```python
r = ip.robust_vs_nominal(game)
print("Using the midpoints: ", r["nominal_survivors"])
print("Whatever the numbers:", r["robust_survivors"])
```

```output
Using the midpoints:  {'Ada': ['Discount'], 'Ben': ['Discount']}
Whatever the numbers: {'Ada': ['Premium', 'Discount'], 'Ben': ['Discount']}
```

With the midpoints, everyone discounts. But that isn't certain: for some numbers in Ada's range, staying premium makes sense for her.

## What should you check?

Instead of researching every number, ask which one settles it:

```python
for q in ip.questions(ip.elicitation_targets(game)):
    print("-", q)
```

```output
- How good is it for Ada to play Premium when Ben plays Discount? (currently somewhere in [1, 4]. If it is below 3, then 'Ada never plays Premium' holds for sure.)
```

One question, with the value that decides it. The 6.5 to 7.5 range doesn't matter at all, so don't spend time on it.

## Try it

- Narrow Ada's range to `[1, 2.5]` and run everything again.
- Make Ben's 7 uncertain as well, say `[5, 7]`. What is worth asking now?
