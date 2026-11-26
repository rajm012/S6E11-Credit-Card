"""5-fold GBDT training (lgb / xgb / cat). Saves OOF + averaged test preds.

usage: python src/train_gbdt.py --model lgb --feats fe --orig 1 --name lgb_fe_orig
"""
import argparse, time, json
import numpy as np
from sklearn.metrics import roc_auc_score
import common as C

p = argparse.ArgumentParser()
p.add_argument("--model", default="lgb", choices=["lgb", "xgb", "cat"])
p.add_argument("--feats", default="base")
p.add_argument("--orig", type=int, default=1, help="append original data to each training fold")
p.add_argument("--name", required=True)
p.add_argument("--params", default="{}", help="json overrides")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

tr, te, og, feats = C.add_features(*C.load(), kind=args.feats)
y = tr[C.TARGET].values
X, Xt, Xo, yo = tr[feats], te[feats], og[feats], og[C.TARGET].values
cat_feats = [f for f in feats if f in C.CAT]
over = json.loads(args.params)

oof = np.zeros(len(tr)); tp = np.zeros(len(te))
t0 = time.time()
for k, (a, b) in enumerate(C.folds(y)):
    Xa, ya = X.iloc[a], y[a]
    if args.orig:
        import pandas as pd
        Xa = pd.concat([Xa, Xo], ignore_index=True); ya = np.concatenate([ya, yo])
    if args.model == "lgb":
        import lightgbm as lgb
        prm = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_child_samples=50,
                   feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                   cat_smooth=10, max_cat_to_onehot=8, n_estimators=10000, verbose=-1,
                   random_state=args.seed + k, n_jobs=16)
        prm.update(over)
        m = lgb.LGBMClassifier(**prm)
        m.fit(Xa, ya, eval_set=[(X.iloc[b], y[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(300, verbose=False)])
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]; tp += m.predict_proba(Xt)[:, 1] / C.N_FOLDS
        it = m.best_iteration_
    elif args.model == "xgb":
        import xgboost as xgb
        prm = dict(learning_rate=0.03, max_depth=6, min_child_weight=5, subsample=0.8,
                   colsample_bytree=0.6, reg_lambda=5.0, n_estimators=10000, tree_method="hist",
                   device="cuda", enable_categorical=True, max_cat_to_onehot=8, eval_metric="auc",
                   early_stopping_rounds=300, random_state=args.seed + k)
        prm.update(over)
        m = xgb.XGBClassifier(**prm)
        m.fit(Xa, ya, eval_set=[(X.iloc[b], y[b])], verbose=False)
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]; tp += m.predict_proba(Xt)[:, 1] / C.N_FOLDS
        it = m.best_iteration
    else:
        from catboost import CatBoostClassifier, Pool
        prm = dict(learning_rate=0.05, depth=6, l2_leaf_reg=5, iterations=20000, eval_metric="AUC",
                   task_type="GPU", od_type="Iter", od_wait=400, random_seed=args.seed + k, verbose=0,
                   border_count=254)
        prm.update(over)
        def tocb(d):
            d = d.copy()
            for c in cat_feats: d[c] = d[c].astype(str)
            return d
        m = CatBoostClassifier(**prm)
        m.fit(Pool(tocb(Xa), ya, cat_features=cat_feats), eval_set=Pool(tocb(X.iloc[b]), y[b], cat_features=cat_feats),
              use_best_model=True)
        oof[b] = m.predict_proba(tocb(X.iloc[b]))[:, 1]; tp += m.predict_proba(tocb(Xt))[:, 1] / C.N_FOLDS
        it = m.get_best_iteration()
    print(f"fold {k} auc={roc_auc_score(y[b], oof[b]):.5f} iters={it} t={time.time()-t0:.0f}s", flush=True)

auc = C.save(args.name, oof, tp, y)
C.write_sub(args.name, te["id"].values, tp)
print(f"== {args.name} CV AUC {auc:.5f}")
