# Your first game

Two cafés, one price war: describe it, solve it, and see why it ends badly.

Ada and Ben run cafés next door to each other. Each week both choose a price, **Premium** or **Discount**, without knowing what the other will do.

- If both stay premium, each earns 6.
- If one discounts alone, they take the customers and earn 7. The other earns 2.
- If both discount, each earns 3.

## Describe it

A game is a table of payoffs. Rows are Ada's choices and columns are Ben's. The first table holds Ada's earnings, the second Ben's.

```python
import interplay as ip

cafes = ip.Game.from_bimatrix(
    [[6, 2], [7, 3]],          # Ada
    [[6, 7], [2, 3]],          # Ben
    players=["Ada", "Ben"],
    strategies=[["Premium", "Discount"], ["Premium", "Discount"]])
print(cafes)
```

```output
Ada (rows) vs Ben (cols)
           Premium   Discount 
Premium      6,6       2,7    
Discount     7,2       3,3
```

You can change any code on this page and press **Run** (or Ctrl+Enter). It runs in your browser, nothing is sent anywhere.

## What will they do?

Look at it from Ada's side. If Ben stays premium, discounting pays 7 instead of 6. If Ben discounts, it pays 3 instead of 2. Discounting is better *whatever Ben does*. We say it **dominates** staying premium.

interplay finds such choices and removes them, and it tells you by how much they lose:

```python
result = ip.iterated_elimination(cafes)
for round_ in result.rounds:
    for c in round_:
        print(f"{c.player_name} never plays {c.dominated}: {list(c.mixture)[0]} is better by at least {c.margin:g}")
print("What is left:", result.survivors)
```

```output
Ada never plays Premium: Discount is better by at least 1
Ben never plays Premium: Discount is better by at least 1
What is left: {'Ada': ['Discount'], 'Ben': ['Discount']}
```

## Is anyone tempted to change?

A **Nash equilibrium** is an outcome where nobody gains by changing their own choice alone.

```python
for p in ip.pure_nash(cafes):
    print(cafes.profile_label(p), "pays", cafes.U[p])
```

```output
('Discount', 'Discount') pays [3. 3.]
```

Both discount and earn 3, although 6 each was on the table. That is the *Prisoner's Dilemma*, and it is why price wars are hard to stop.

```python
print("Nobody can do better without hurting the other:")
for p in ip.pareto_pure(cafes):
    print("  ", cafes.profile_label(p))
```

```output
Nobody can do better without hurting the other:
   ('Premium', 'Premium')
   ('Premium', 'Discount')
   ('Discount', 'Premium')
```

The equilibrium isn't on that list.

## Try it

- Change Ada's 7 to a 5 in the first cell, then run the equilibrium cell again. Is it enough if only Ada loses her appetite for discounting?
- Make both 7s a 5. How many equilibria are there now?

The next lessons look at ways out: dealing with uncertain numbers, making agreements, caring about each other and meeting again.
