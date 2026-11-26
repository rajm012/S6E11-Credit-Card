"""Shared data loading, folds, feature engineering and OOF bookkeeping."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

import os
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))
ORIG = Path(os.environ.get("ORIG_FILE", DATA / "original" / "credit_card_fraud_2026.csv"))
OUT = Path(os.environ.get("OUT_DIR", ROOT))
OOF = OUT / "oof"
SUB = OUT / "submissions"
OOF.mkdir(parents=True, exist_ok=True)
SUB.mkdir(parents=True, exist_ok=True)

TARGET = "is_fraud"
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
       "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score",
       "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
        "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
BASE = NUM + CAT + BOOL
N_FOLDS = 5
SEED = 42


def load():
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    if ORIG.exists():
        og = pd.read_csv(ORIG).drop(columns=["transaction_id"])
    else:  # original data is optional (it hurt CV per discussions)
        og = tr.iloc[:0].copy()
    og["id"] = -1
    for df in (tr, te, og):
        for c in BOOL:
            df[c] = df[c].astype(str).str.lower().eq("true").astype(np.int8)
    tr[TARGET] = tr[TARGET].astype(int)
    og[TARGET] = og[TARGET].astype(int)
    # consistent category codes
    for c in CAT:
        cats = sorted(set(tr[c]) | set(te[c]) | set(og[c]))
        for df in (tr, te, og):
            df[c] = pd.Categorical(df[c], categories=cats)
    return tr, te, og


def folds(y):
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros(len(y)), y))


def add_features(tr, te, og, kind="base"):
    """Return (tr, te, og, feature_list) with engineered columns added.

    kinds: base | fe  (fe = count encodings + original-data target encodings + a few ratios)
    """
    feats = list(BASE)
    if kind == "base":
        return tr, te, og, feats
    full = pd.concat([tr[BASE], te[BASE], og[BASE]], axis=0, ignore_index=True)
    prior = og[TARGET].mean()
    for c in BASE:
        key = full[c].astype(str)
        vc = key.value_counts()
        # original-data target encoding (smoothed); original is separate from the competition labels -> no leak
        g = og.groupby(og[c].astype(str), observed=True)[TARGET].agg(["sum", "count"])
        te_map = (g["sum"] + 20 * prior) / (g["count"] + 20)
        for df in (tr, te, og):
            k = df[c].astype(str)
            df[f"cnt_{c}"] = k.map(vc).astype(np.float32)
            df[f"ote_{c}"] = k.map(te_map).fillna(prior).astype(np.float32)
        feats += [f"cnt_{c}", f"ote_{c}"]
    for df in (tr, te, og):
        df["amt_bal_ratio"] = (df.amount_usd / (df.account_balance_usd + 1)).astype(np.float32)
        df["amt_per_txn"] = (df.amount_usd / (df.txn_count_last_24h + 1)).astype(np.float32)
        df["risk_x_vel"] = (df.merchant_risk_score * df.velocity_score).astype(np.float32)
        df["n_flags"] = df[BOOL].sum(axis=1).astype(np.int8) + (df.cvv_retry_count > 0).astype(np.int8)
        df["amt_cents"] = ((df.amount_usd * 100).round() % 100).astype(np.int16)
        df["night"] = df.time_of_day_hour.isin([0, 1, 2, 3, 4, 5]).astype(np.int8)
    feats += ["amt_bal_ratio", "amt_per_txn", "risk_x_vel", "n_flags", "amt_cents", "night"]
    return tr, te, og, feats


def save(name, oof, test_pred, y):
    auc = roc_auc_score(y, oof)
    np.save(OOF / f"{name}_oof.npy", oof)
    np.save(OOF / f"{name}_test.npy", test_pred)
    return auc


def write_sub(name, test_ids, pred):
    path = SUB / f"{name}.csv"
    pd.DataFrame({"id": test_ids, TARGET: pred}).to_csv(path, index=False)
    return path
