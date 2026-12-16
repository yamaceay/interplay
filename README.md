# ai-stuff

Small experiments from before the LLM era, now with one grown-up branch:

| path | what |
|---|---|
| `gamelab/` | toolkit for finite n-player games built on one idea, deviation gains (see below) |
| `st.py` | the original dominance script, fixed and rebuilt on `gamelab` |
| `em.py` | EM for Gaussian mixtures + AIC/BIC model selection (bugs fixed) |
| `bool/` | tiny perceptrons for AND/OR/NOT/XOR (torch) |

## gamelab in 30 seconds

```bash
pip install -r requirements.txt
python -m gamelab demo list
python -m gamelab demo weak_order_dependence     # order of weak elimination changes the answer
python -m gamelab demo mixed_dominance_example   # dominated only by a mixed strategy
python -m gamelab analyze payoff.json            # the original 4x4 game
python st.py -p payoff.json                      # old CLI, correct now
pytest -q
```

```python
import gamelab as gl
g = gl.library.chicken()
gl.iterated_elimination(g, "strict", "mixed").survivors
gl.correlated_equilibrium(g, "CE", "welfare")      # beats every Nash equilibrium on welfare
print(gl.to_markdown(gl.analyze(g)))
```

**Deviation ansatz.** For player *i*, `D_i[a→b](s₋ᵢ) = u_i(b,s₋ᵢ) − u_i(a,s₋ᵢ)`.
Dominance, never-best-response, CE, CCE and Nash are all linear (Nash: bilinear)
conditions on this one tensor, with different quantifiers. Regret-learning dynamics
are the online version of the same conditions. See `gamelab/deviation.py`.

Payoffs can be intervals (`payoffs_low` / `payoffs_high`); `gamelab` then reports
which conclusions are robust and which single payoffs are worth asking about —
the hook for LLM-assisted modelling (`gamelab/ai/`).
