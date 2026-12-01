**10th place: one small stacker trick that held up on private**

Thanks to everyone who shared OOF banks. My final submission was a stack of about 200 public and own models, and nearly all of the work was the stacker. One change to it was worth sharing.

**Setup**
- Level 2 is a logistic regression (C=0.005) on the logit of each model's OOF rank.
- Nested CV on the shared 5 folds (StratifiedKFold, seed 42), so every CV number is honest.

**The trick: fit the stacker only on the hard rows**

Most rows are obvious non-fraud, and the stacker spends its capacity ranking them. So I fit it only on:
1. rows outside the zero-fraud zones (merchant-risk/velocity regions with 0 frauds in train), and
2. rows where the average logit-rank of the top 10 models is above the 60th percentile.

That leaves about 40% of rows but 97.8% of the frauds. The fitted model still scores every row. The mask uses only OOF predictions, no labels, so the CV stays honest.

```python
s10 = X_oof[:, :10].mean(1)                     # top-10 members, logit-rank
mask = ~zone & (s10 > np.quantile(s10, 0.6))
lr.fit(X_oof[mask], y[mask])                    # inside each outer fold
pred = lr.decision_function(X_test)             # score all rows
```

**Results**

| | Nested CV | Public | Private |
|---|---|---|---|
| Plain LR stack | 0.95246 | 0.95272 | 0.94961 |
| Focused LR stack | 0.95259 | 0.95326 | 0.94975 |

CV, public and private all moved the same way. Quantiles from 0.5 to 0.8 gave nearly the same CV. Soft weights instead of a hard cut were slightly worse.

**Other notes**
- The GPT-2 target-first LM members got the largest stack weights by far.
- A LightGBM stacker was worse than plain LR (0.95167 CV).
- Keeping only the top 40 or top 100 members hurt. Weak but different members matter.
