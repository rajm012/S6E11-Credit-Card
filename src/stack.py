"""Nested-CV stacker over own OOFs + public banks.

Features: logit of (rank / n) per member, computed separately on OOF and test.
Level-2: L2 logistic regression. Honest score: for each fold k the stacker is fit on the other folds' OOF rows.
Also reports greedy forward selection (members chosen inside each outer fold).

usage: python src/stack.py --name stack_v1 [--banks data/banks] [--C 0.05] [--zones 1]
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
p.add_argument("--C", type=float, default=0.05)
p.add_argument("--zones", type=int, default=1)
p.add_argument("--corr_max", type=float, default=0.9995, help="drop near-duplicate members")
p.add_argument("--select", type=int, default=0, help="if >0, greedy forward-select this many members inside each fold")
args = p.parse_args()

tr = pd.read_csv(C.DATA / "train.csv"); te = pd.read_csv(C.DATA / "test.csv")
y = tr[C.TARGET].values.astype(int)
fold_id = np.zeros(len(y), int)
for k, (_, b) in enumerate(C.folds(y)):
    fold_id[b] = k

members = {}
for f in sorted(C.OOF.glob("*_oof.npy")):
    n = f.name[:-8]
    if n.startswith(("tmp", "stack")):  # never feed a stack back into itself
        continue
    o, t = np.load(f), np.load(C.OOF / f"{n}_test.npy")
    members["own:" + n] = (o, t, roc_auc_score(y, o))
broot = Path(args.banks)
if broot.exists():
    for d in sorted(broot.iterdir()):
        if d.is_dir():
            for k, v in B.load_bank(d, y).items():
                members[f"{d.name[:24]}:{k}"] = v


def lr(v):
    r = (rankdata(v) - 0.5) / len(v)
    return np.log(r / (1 - r)).astype(np.float32)


names = sorted(members, key=lambda k: -members[k][2])
# dedupe near-identical members (rank correlation via logit-rank pearson)
Xo_all = {n: lr(members[n][0]) for n in names}
keep = []
for n in names:
    if all(abs(np.corrcoef(Xo_all[n][::7], Xo_all[m][::7])[0, 1]) < args.corr_max for m in keep):
        keep.append(n)
print(f"{len(members)} members, {len(keep)} after dedupe; top 15:")
for n in keep[:15]:
    print(f"  {members[n][2]:.5f}  {n}")
Xo = np.column_stack([Xo_all[n] for n in keep])
Xt = np.column_stack([lr(members[n][1]) for n in keep])


def fit_pred(Xa, ya, Xb):
    m = LogisticRegression(C=args.C, max_iter=5000)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    m.fit((Xa - mu) / sd, ya)
    return m.decision_function((Xb - mu) / sd), m


def greedy(Xa, ya, kmax):
    chosen, best = [], -1
    for _ in range(kmax):
        cand = None
        for j in range(Xa.shape[1]):
            if j in chosen:
                continue
            s = Xa[:, chosen + [j]].mean(1) if chosen else Xa[:, j]
            a = roc_auc_score(ya, s)
            if a > (cand[1] if cand else -1):
                cand = (j, a)
        if cand[1] <= best + 1e-6:
            break
        chosen.append(cand[0]); best = cand[1]
    return chosen


oof = np.zeros(len(y))
for k in range(C.N_FOLDS):
    a, b = fold_id != k, fold_id == k
    cols = greedy(Xo[a], y[a], args.select) if args.select else list(range(Xo.shape[1]))
    oof[b], _ = fit_pred(Xo[a][:, cols], y[a], Xo[b][:, cols])
    print(f"fold {k} stack auc={roc_auc_score(y[b], oof[b]):.5f} ({len(cols)} members)", flush=True)
auc = roc_auc_score(y, oof)
cols = greedy(Xo, y, args.select) if args.select else list(range(Xo.shape[1]))
tp, m = fit_pred(Xo[:, cols], y, Xt[:, cols])

flags = ["cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]


def zone(f):
    f = f.copy()
    for c in flags:
        f[c] = f[c].astype(str).map({"True": 1, "False": 0}).fillna(f[c]).astype(float)
    mr, v = f.merchant_risk_score, f.velocity_score
    clean = f[flags].eq(0).all(axis=1)
    return ((mr < 13.1) | ((mr <= 20) & (v <= 4.1)) | (clean & (((mr <= 33.8) & (v <= 4.1)) | ((mr <= 25) & (v <= 6))))).to_numpy()


if args.zones:
    zo, zt = zone(tr), zone(te)
    oofz = rankdata(oof) / len(oof) - 2 * zo
    print(f"zones: train rows {zo.sum()} (frauds {y[zo].sum()}), test rows {zt.sum()}; "
          f"stack {auc:.5f} -> {roc_auc_score(y, oofz):.5f}")
    tp = rankdata(tp) / len(tp) - 2 * zt
    auc = roc_auc_score(y, oofz)
    tp = (tp - tp.min()) / (tp.max() - tp.min())
else:
    tp = rankdata(tp) / len(tp)

C.write_sub(args.name, te["id"].values, tp)
np.save(C.OOF / f"stack_{args.name}_oof.npy".replace("stack_stack", "stack"), oof)
w = dict(zip([keep[c] for c in cols], np.round(m.coef_[0], 4).tolist()))
Path(C.OUT / "notes").mkdir(exist_ok=True)
json.dump({"cv": auc, "members": w}, open(C.OUT / "notes" / f"{args.name}_weights.json", "w"), indent=1)
print(f"== {args.name} nested-CV stack AUC {auc:.5f}")
