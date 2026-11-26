"""Key construction (exact values + digit keys) and leak-free in-fold target encoding."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import common as C

FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
          "velocity_score", "merchant_risk_score"]
INTS = [c for c in C.NUM if c not in FLOATS]


def build_keys(tr, te, level=1):
    """Integer-coded key columns over train+test. Returns (Ktr, Kte, names)."""
    df = pd.concat([tr.drop(columns=[C.TARGET]), te], ignore_index=True)
    keys = {}
    for c in C.CAT + C.BOOL + INTS:
        keys[c] = df[c].astype(str)
    for c in FLOATS:
        v = np.round(df[c].values * 100).astype(np.int64)  # value in hundredths
        ip, d1, d2 = v // 100, (v // 10) % 10, v % 10
        keys[c] = pd.Series(v).astype(str)
        keys[f"{c}_int"] = pd.Series(ip).astype(str)
        keys[f"{c}_d1"] = pd.Series(d1).astype(str)
        if c not in ("velocity_score", "merchant_risk_score"):
            keys[f"{c}_d2"] = pd.Series(d2).astype(str)
            keys[f"{c}_d12"] = pd.Series(v % 100).astype(str)
        keys[f"{c}_i10"] = pd.Series(ip % 10).astype(str)
        keys[f"{c}_i10d1"] = pd.Series((ip % 10) * 10 + d1).astype(str)
    if level >= 2:
        # a few pairwise keys among the strongest columns
        strong = ["merchant_risk_score_int", "velocity_score_int", "cvv_retry_count", "auth_method",
                  "is_new_merchant", "merchant_category", "customer_age", "txn_count_last_24h"]
        for i, a in enumerate(strong):
            for b in strong[i + 1:]:
                keys[f"{a}__{b}"] = keys[a] + "_" + keys[b]
    names = list(keys)
    K = np.empty((len(df), len(names)), dtype=np.int32)
    for j, n in enumerate(names):
        K[:, j] = pd.factorize(keys[n])[0]
    n = len(tr)
    return K[:n], K[n:], names


def _te(Kfit, yfit, Kapp, m):
    p = yfit.mean()
    out = np.empty(Kapp.shape, dtype=np.float32)
    for j in range(Kfit.shape[1]):
        L = max(Kfit[:, j].max(), Kapp[:, j].max()) + 1
        s = np.bincount(Kfit[:, j], weights=yfit, minlength=L)
        c = np.bincount(Kfit[:, j], minlength=L)
        enc = (s + m * p) / (c + m)
        out[:, j] = enc[Kapp[:, j]]
    return out


def counts(Ktr, Kte):
    K = np.vstack([Ktr, Kte])
    out = np.empty(K.shape, dtype=np.float32)
    for j in range(K.shape[1]):
        out[:, j] = np.bincount(K[:, j])[K[:, j]]
    return out[: len(Ktr)], out[len(Ktr):]


def fold_te(Ktr_all, y_all, idx_fit, idx_val, Kte, m=30, inner=5, seed=0):
    """TE for one outer fold. Fit rows get inner-OOF encodings; val/test get full-fit encodings."""
    Kf, yf = Ktr_all[idx_fit], y_all[idx_fit]
    Efit = np.empty(Kf.shape, dtype=np.float32)
    skf = StratifiedKFold(inner, shuffle=True, random_state=seed)
    for a, b in skf.split(Kf, yf):
        Efit[b] = _te(Kf[a], yf[a], Kf[b], m)
    Eval = _te(Kf, yf, Ktr_all[idx_val], m)
    Ete = _te(Kf, yf, Kte, m)
    return Efit, Eval, Ete


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))
