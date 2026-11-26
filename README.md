# Kaggle Playground Series S6E11 — Credit Card Fraud Detection

Competition: https://www.kaggle.com/competitions/playground-series-s6e11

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

Leaderboard on 2026-11-26: #1 0.97051, #2 0.96601, #20 ≈ 0.958 (3,176 teams).

## Layout
```
data/          competition + original data (git-ignored)
src/           training scripts
oof/           out-of-fold + test predictions per model (git-ignored, .npy)
submissions/   submission CSVs (git-ignored)
results.md     experiment log (CV and public LB)
```

## Validation
5-fold StratifiedKFold (seed 42) on the competition train set, with the same fold IDs for every model so the
OOF predictions can be stacked. The original data goes into the training folds only and is never used for scoring.
