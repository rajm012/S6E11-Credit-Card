"""Models on in-fold target encodings + digit keys.

usage: python src/train_te.py --model lgb --name lgb_te_l3 --params '{"num_leaves":3}'
models: lgb | xgb | glm | glmboost | cat
"""
import argparse, json, time
import numpy as np
from sklearn.metrics import roc_auc_score
import common as C
import features as F

p = argparse.ArgumentParser()
p.add_argument("--model", default="lgb")
p.add_argument("--name", required=True)
p.add_argument("--params", default="{}")
p.add_argument("--m", type=float, default=30)
p.add_argument("--level", type=int, default=1)
p.add_argument("--raw", type=int, default=1, help="also feed raw numeric columns + counts")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--folds", default="0,1,2,3,4")
p.add_argument("--device", default="cuda")
p.add_argument("--jobs", type=int, default=8)
p.add_argument("--mask", default="", help="bool .npy over train rows: fit only on these (val/test still scored on all)")
args = p.parse_args()
over = json.loads(args.params)

tr, te, _ = C.load()
y = tr[C.TARGET].values.astype(float)
Ktr, Kte, names = F.build_keys(tr, te, level=args.level)
CNTtr, CNTte = F.counts(Ktr, Kte)
RAWtr = np.column_stack([tr[C.NUM + C.BOOL].values.astype(np.float32), tr[C.CAT].apply(lambda s: s.cat.codes).values]).astype(np.float32)
RAWte = np.column_stack([te[C.NUM + C.BOOL].values.astype(np.float32), te[C.CAT].apply(lambda s: s.cat.codes).values]).astype(np.float32)
print(f"{len(names)} key columns", flush=True)

oof = np.full(len(tr), np.nan); tp = np.zeros(len(te)); nf = 0
use_folds = [int(f) for f in args.folds.split(",")]
t0 = time.time()
for k, (a, b) in enumerate(C.folds(y.astype(int))):
    if k not in use_folds:
        continue
    Ea, Eb, Et = F.fold_te(Ktr, y, a, b, Kte, m=args.m, seed=args.seed + k)
    if args.mask:  # specialist: keep TE fitted on all training rows, fit the model on masked rows only
        mk = np.load(args.mask)[a]
        a, Ea = a[mk], Ea[mk]
    La, Lb, Lt = F.logit(Ea), F.logit(Eb), F.logit(Et)
    if args.raw:
        Xa = np.hstack([La, RAWtr[a], CNTtr[a]]); Xb = np.hstack([Lb, RAWtr[b], CNTtr[b]]); Xt = np.hstack([Lt, RAWte, CNTte])
    else:
        Xa, Xb, Xt = La, Lb, Lt
    if args.model == "lgb":
        import lightgbm as lgb
        prm = dict(objective="binary", learning_rate=0.03, num_leaves=3, min_child_samples=200,
                   feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                   n_estimators=20000, verbose=-1, random_state=args.seed + k, n_jobs=args.jobs)
        prm.update(over)
        m = lgb.LGBMClassifier(**prm)
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc", callbacks=[lgb.early_stopping(500, verbose=False)])
        pb, pt, it = m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1], m.best_iteration_
    elif args.model == "xgb":
        import xgboost as xgb
        prm = dict(learning_rate=0.03, max_depth=2, min_child_weight=20, subsample=0.8, colsample_bytree=0.5,
                   reg_lambda=10.0, n_estimators=20000, tree_method="hist", device=args.device, n_jobs=args.jobs,
                   eval_metric="auc", early_stopping_rounds=500, random_state=args.seed + k)
        prm.update(over)
        m = xgb.XGBClassifier(**prm)
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], verbose=False)
        pb, pt, it = m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1], m.best_iteration
    elif args.model in ("glm", "glmboost"):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(La)
        g = LogisticRegression(C=over.pop("C", 1.0), max_iter=2000)
        g.fit(sc.transform(La), y[a])
        za, zb, zt = (g.decision_function(sc.transform(L)) for L in (La, Lb, Lt))
        pb, pt, it = 1 / (1 + np.exp(-zb)), 1 / (1 + np.exp(-zt)), 0
        if args.model == "glmboost":
            import lightgbm as lgb
            prm = dict(objective="binary", learning_rate=0.02, num_leaves=4, min_child_samples=300,
                       feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                       n_estimators=20000, verbose=-1, random_state=args.seed + k, n_jobs=args.jobs)
            prm.update(over)
            m = lgb.LGBMClassifier(**prm)
            m.fit(Xa, y[a], init_score=za, eval_set=[(Xb, y[b])], eval_init_score=[zb], eval_metric="auc",
                  callbacks=[lgb.early_stopping(500, verbose=False)])
            pb = 1 / (1 + np.exp(-(m.predict(Xb, raw_score=True) + zb)))
            pt = 1 / (1 + np.exp(-(m.predict(Xt, raw_score=True) + zt)))
            it = m.best_iteration_
    elif args.model == "cat":
        from catboost import CatBoostClassifier
        prm = dict(learning_rate=0.05, depth=3, l2_leaf_reg=10, iterations=30000, eval_metric="AUC",
                   task_type="GPU", od_type="Iter", od_wait=600, random_seed=args.seed + k, verbose=0)
        prm.update(over)
        m = CatBoostClassifier(**prm)
        m.fit(Xa, y[a], eval_set=(Xb, y[b]), use_best_model=True)
        pb, pt, it = m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1], m.get_best_iteration()
    oof[b] = pb; tp += pt; nf += 1
    print(f"fold {k} auc={roc_auc_score(y[b], pb):.5f} iters={it} t={time.time()-t0:.0f}s", flush=True)

tp /= nf
mask = ~np.isnan(oof)
auc = roc_auc_score(y[mask], oof[mask])
if mask.all():
    C.save(args.name, oof, tp, y)
    C.write_sub(args.name, te["id"].values, tp)
print(f"== {args.name} CV AUC {auc:.5f} (folds {args.folds})")
