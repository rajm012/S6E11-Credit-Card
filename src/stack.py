"""Nested-CV stacker over own OOFs + public banks.

Features: logit of (rank / n) per member, computed separately on OOF and test.
Level-2 options: lr (L2 logistic regression), lgb (shallow LightGBM on members + a few raw columns).
Honest score: for each fold k the stacker is fit on the other folds' OOF rows only.

usage: python src/stack.py --name stack_v3 --l2 lr --C 0.05 [--rebuild 1]
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import common as C
import banks as B

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--banks", default="data/banks")
p.add_argument("--l2", default="lr", choices=["lr", "lgb"])
p.add_argument("--C", type=float, default=0.05)
p.add_argument("--zones", type=int, default=1)
p.add_argument("--corr_max", type=float, default=0.9995)
p.add_argument("--rebuild", type=int, default=0)
p.add_argument("--top", type=int, default=0, help="keep only the N best members by OOF AUC (0 = all)")
p.add_argument("--exclude", default="", help="regex of member names to drop")
p.add_argument("--params", default="{}")
p.add_argument("--submit_name", default=None)
p.add_argument("--focus", type=float, default=0.0,
               help="fit L2 only on non-zone rows whose mean top-10 member logit-rank is above this train quantile")
args = p.parse_args()

tr = pd.read_csv(C.DATA / "train.csv"); te = pd.read_csv(C.DATA / "test.csv")
y = tr[C.TARGET].values.astype(int)
fold_id = np.zeros(len(y), int)
for k, (_, b) in enumerate(C.folds(y)):
    fold_id[b] = k


def lr(v):
    r = (rankdata(v) - 0.5) / len(v)
    return np.log(r / (1 - r)).astype(np.float32)


POOL = C.OOF / "pool.npz"
if args.rebuild or not POOL.exists():
    members = {}
    for f in sorted(C.OOF.glob("*_oof.npy")):
        n = f.name[:-8]
        if n.startswith(("tmp", "stack")) or not (C.OOF / f"{n}_test.npy").exists():
            continue
        o, t = np.load(f), np.load(C.OOF / f"{n}_test.npy")
        members["own:" + n] = (o, t, roc_auc_score(y, o))
    broot = Path(args.banks)
    for d in sorted(broot.iterdir()) if broot.exists() else []:
        if d.is_dir():
            for k, v in B.load_bank(d, y, verbose=False).items():
                members[f"{d.name.split('_')[0]}:{k}"] = v
    names = sorted(members, key=lambda k: -members[k][2])
    Xo_all = {n: lr(members[n][0]) for n in names}
    keep = []
    for n in names:
        if all(abs(np.corrcoef(Xo_all[n][::7], Xo_all[m][::7])[0, 1]) < args.corr_max for m in keep):
            keep.append(n)
    np.savez(POOL, names=np.array(keep), auc=np.array([members[n][2] for n in keep]),
             Xo=np.column_stack([Xo_all[n] for n in keep]), Xt=np.column_stack([lr(members[n][1]) for n in keep]))
    print(f"pool rebuilt: {len(members)} members, {len(keep)} after dedupe")
z = np.load(POOL)
names, aucs, Xo, Xt = list(z["names"]), z["auc"], z["Xo"], z["Xt"]
sel = np.ones(len(names), bool)
if args.exclude:
    import re
    sel &= np.array([not re.search(args.exclude, n) for n in names])
if args.top:
    sel &= np.arange(len(names)) < args.top
names = [n for n, s in zip(names, sel) if s]; Xo, Xt = Xo[:, sel], Xt[:, sel]
print(f"{len(names)} members in stack; best single {aucs[sel].max():.5f} ({names[0]})")

flags = ["cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]


def zone(f):
    f = f.copy()
    for c in flags:
        f[c] = f[c].astype(str).map({"True": 1, "False": 0}).fillna(f[c]).astype(float)
    mr, v = f.merchant_risk_score, f.velocity_score
    clean = f[flags].eq(0).all(axis=1)
    return ((mr < 13.1) | ((mr <= 20) & (v <= 4.1)) | (clean & (((mr <= 33.8) & (v <= 4.1)) | ((mr <= 25) & (v <= 6))))).to_numpy()


RAW = ["merchant_risk_score", "velocity_score", "cvv_retry_count", "customer_age", "txn_count_last_24h"]
over = json.loads(args.params)


def fit_pred(Xa, ya, Xb, Ra=None, Rb=None):
    if args.l2 == "lr":
        m = LogisticRegression(C=args.C, max_iter=5000)
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
        m.fit((Xa - mu) / sd, ya)
        return m.decision_function((Xb - mu) / sd), m
    import lightgbm as lgb
    prm = dict(objective="binary", learning_rate=0.02, num_leaves=4, min_child_samples=500,
               feature_fraction=0.3, bagging_fraction=0.7, bagging_freq=1, lambda_l2=20.0,
               n_estimators=over.pop("n_estimators", 1500), verbose=-1, n_jobs=8)
    prm.update(over)
    m = lgb.LGBMClassifier(**prm)
    m.fit(np.hstack([Xa, Ra]), ya)
    return m.predict(np.hstack([Xb, Rb]), raw_score=True), m


Rtr, Rte = tr[RAW].values.astype(np.float32), te[RAW].values.astype(np.float32)
fit_mask = np.ones(len(y), bool)
if args.focus:  # label-free mask: OOF member scores + zone rule only
    s10 = Xo[:, :10].mean(1)
    fit_mask = ~zone(tr) & (s10 > np.quantile(s10, args.focus))
    print(f"focus: fitting on {fit_mask.mean():.2f} of rows, {y[fit_mask].sum() / y.sum():.4f} of frauds")
oof = np.zeros(len(y))
for k in range(C.N_FOLDS):
    a, b = (fold_id != k) & fit_mask, fold_id == k
    oof[b], _ = fit_pred(Xo[a], y[a], Xo[b], Rtr[a], Rtr[b])
    print(f"fold {k} stack auc={roc_auc_score(y[b], oof[b]):.5f}", flush=True)
auc_raw = roc_auc_score(y, oof)
tp, m = fit_pred(Xo[fit_mask], y[fit_mask], Xt, Rtr[fit_mask], Rte)

auc = auc_raw
if args.zones:
    zo, zt = zone(tr), zone(te)
    auc = roc_auc_score(y, rankdata(oof) / len(oof) - 2 * zo)
    tp = rankdata(tp) / len(tp) - 2 * zt
    tp = (tp - tp.min()) / (tp.max() - tp.min())
    print(f"zones: {auc_raw:.5f} -> {auc:.5f}")
else:
    tp = rankdata(tp) / len(tp)

C.write_sub(args.submit_name or args.name, te["id"].values, tp)
np.save(C.OOF / f"stack_{args.name}_oof.npy", oof)
info = {"cv": auc, "cv_nozones": auc_raw, "l2": args.l2, "C": args.C, "focus": args.focus, "n_members": len(names)}
if args.l2 == "lr":
    info["members"] = dict(zip(names, np.round(m.coef_[0], 4).tolist()))
(C.OUT / "notes").mkdir(exist_ok=True)
json.dump(info, open(C.OUT / "notes" / f"{args.name}.json", "w"), indent=1)
print(f"== {args.name} [{args.l2}] nested-CV stack AUC {auc:.5f} (no zones {auc_raw:.5f})")
