"""Additive model: L2 logistic regression on sparse one-hot of every key (exact values + digit keys).

Each distinct value gets its own weight -> a regularised GAM. No target encoding, so no nesting needed.
usage: python src/train_ohe.py --name ohe_lr --C 0.05 [--folds 0]
"""
import argparse, time
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import common as C
import features as F

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--C", type=float, default=0.05)
p.add_argument("--level", type=int, default=1)
p.add_argument("--minc", type=int, default=1, help="values seen fewer times than this share one bucket")
p.add_argument("--folds", default="0,1,2,3,4")
args = p.parse_args()

tr, te, _ = C.load()
y = tr[C.TARGET].values
Ktr, Kte, names = F.build_keys(tr, te, level=args.level)
K = np.vstack([Ktr, Kte])
cols, off = [], 0
for j in range(K.shape[1]):
    k = K[:, j]
    cnt = np.bincount(k)
    k = np.where(cnt[k] < args.minc, cnt.size, k)  # rare -> shared bucket
    _, k = np.unique(k, return_inverse=True)
    cols.append(k + off); off += k.max() + 1
rows = np.repeat(np.arange(len(K)), K.shape[1])
X = sp.csr_matrix((np.ones(rows.size, dtype=np.float32), (rows, np.column_stack(cols).ravel())), shape=(len(K), off))
Xtr, Xte = X[: len(tr)], X[len(tr):]
print(f"{len(names)} keys -> {off} one-hot columns", flush=True)

oof = np.full(len(tr), np.nan); tp = np.zeros(len(te)); nf = 0
use = [int(f) for f in args.folds.split(",")]
t0 = time.time()
for k, (a, b) in enumerate(C.folds(y)):
    if k not in use:
        continue
    m = LogisticRegression(C=args.C, max_iter=3000, tol=1e-6)
    m.fit(Xtr[a], y[a])
    oof[b] = m.decision_function(Xtr[b]); tp += m.decision_function(Xte); nf += 1
    print(f"fold {k} auc={roc_auc_score(y[b], oof[b]):.5f} t={time.time()-t0:.0f}s", flush=True)
tp /= nf
mask = ~np.isnan(oof)
auc = roc_auc_score(y[mask], oof[mask])
if mask.all():
    C.save(args.name, 1 / (1 + np.exp(-oof)), 1 / (1 + np.exp(-tp)), y)
    C.write_sub(args.name, te["id"].values, 1 / (1 + np.exp(-tp)))
print(f"== {args.name} CV AUC {auc:.5f} (folds {args.folds})")
