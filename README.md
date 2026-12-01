# Kaggle Playground Series S6E11 — Credit Card Fraud Detection (10/3768)

Competition: https://www.kaggle.com/competitions/playground-series-s6e11

## Final result

**10th of 3,768 teams**, private ROC AUC **0.94975** (top 3: 0.95019 / 0.95006 / 0.95006).

| Submission | Nested CV | Public LB | Private LB |
|---|---|---|---|
| **s6_f06**: focused LR stack | 0.95259 | 0.95326 | **0.94975** |
| s5_lr: LR stack, 208 members | 0.95246 | 0.95272 | 0.94961 |
| stack_v1: LR stack, 142 members | 0.95229 | 0.95262 | 0.94945 |
| glm_te: single GLM on target encodings | 0.94913 | 0.94870 | 0.94630 |

CV, public and private rank the four submissions in the same order, so the nested CV was a reliable guide.
The full experiment log is in [results.md](results.md); the write-up is in [notes/discussion_post.md](notes/discussion_post.md).

## Approach

1. **Own models.** The target is close to additive per column, so a GLM and shallow trees (2–4 leaves) on in-fold
   target encodings work best. The encodings use exact values and decimal-digit keys of the float columns, which
   carry generator fingerprints. Adding the original dataset and pair-interaction keys both hurt CV.
2. **Public OOF banks.** Out-of-fold and test predictions shared publicly with the same 5 folds (fold IDs verified).
   Files that look like blends or stacks are skipped so no in-sample fits leak into the stack.
3. **Stacker.** L2 logistic regression (C=0.005) on the logit of each member's rank, scored with nested CV.
   The GPT-2 "target-first" language-model members get the largest weights.
4. **Focused fit.** The final stacker is fit only on rows outside the zero-fraud zones whose mean top-10 member
   rank is above the 60th percentile (40% of rows, 97.8% of frauds), then scores every row.
5. **Zero-fraud zones.** Merchant-risk / velocity regions with no frauds in train are pushed to the bottom of the
   ranking (+0.00005 AUC).

## Problem statement

Predict the probability that a credit-card transaction is fraudulent (`is_fraud`).

| Item | Value |
|---|---|
| Task | Binary classification (probability output) |
| Metric | ROC AUC between predicted probability and observed target |
| Train | 699,960 rows × 24 features + `id` + `is_fraud` |
| Test | 299,984 rows |
| Positive rate | 1.67% (11,689 frauds) |
| Missing values | none |
| Extra data | Original dataset `uditjain13/credit-card-fraud-detection-2026` (20,000 rows, same schema, fraud rate 1.70%). The competition data was synthesized from it. |
| Submission | `id,is_fraud` (probability) |
| Limits | 10 submissions/day, 2 final selections, team size ≤ 3 |
| Deadline | 2026-11-30 23:59 UTC |

### Features
- **Numeric**: `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`,
  `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`,
  `time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes`
- **Categorical**: `merchant_category` (12), `card_type` (5), `auth_method` (5), `channel` (5), `device_type` (8)
- **Boolean**: `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`,
  `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`

### EDA notes (single-feature AUC)
`merchant_risk_score` 0.749, `velocity_score` 0.711, `cvv_retry_count` 0.708, `auth_method` 0.687,
`is_new_merchant` 0.642, `merchant_category` 0.639, `customer_age` 0.625, `txn_count_last_24h` 0.620.
Several features (`card_age_months`, `time_of_day_hour`, `distance_from_home_km`, `account_balance_usd`)
look like near-noise on their own.

## Layout
```
src/common.py      paths, data loading, folds, OOF bookkeeping
src/features.py    exact-value and digit keys, nested in-fold target encoding
src/train_te.py    GLM / LightGBM / XGBoost / CatBoost on target encodings
src/train_gbdt.py  raw-feature GBDT baseline
src/train_ohe.py   sparse one-hot GAM (dead end, kept for reference)
src/banks.py       loader for public OOF/test prediction banks
src/stack.py       nested-CV stacker (LR or LightGBM level 2, --focus, zero-fraud zones)
src/kaggle_job.py  packs src/ into a Kaggle script kernel and pushes it
notes/             weights of the submitted stacks, discussion post
results.md         experiment log
data/ oof/ submissions/   competition data, banks, predictions (git-ignored)
```

## Reproduce
```bash
kaggle competitions download -c playground-series-s6e11 -p data && unzip data/*.zip -d data
python src/train_te.py --model glm --name glm_te
python src/train_te.py --model lgb --name lgb_te_l3 --params '{"num_leaves":3}'
# put public OOF banks in data/banks/<owner>_<dataset>/ (kaggle datasets download ... --unzip)
python src/stack.py --name s6_f06 --C 0.005 --focus 0.6 --rebuild 1
```

## Validation
5-fold StratifiedKFold (seed 42) on the competition train set, with the same fold IDs for every model so the
OOF predictions can be stacked. Target encodings are nested (inner 5-fold) inside each training fold.
