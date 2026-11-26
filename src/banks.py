"""Load public OOF/test prediction banks into aligned (n_train,) / (n_test,) arrays.

Handles csv / parquet / npy files. A file is an OOF file if it has 699,960 rows (or an id column covering
train ids); a test file has 299,984 rows. OOF and test files are paired by name stem.
Every member is checked: finite, aligned to train order, not constant, OOF AUC in a sane range.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import common as C

NTR, NTE = 699960, 299984


def _cols(df):
    """Yield (column_name, values) for prediction-like columns, aligned by id when present."""
    idc = next((c for c in df.columns if c.lower() in ("id", "row_id")), None)
    if idc is not None:
        df = df.sort_values(idc).reset_index(drop=True)
    for c in df.columns:
        if c == idc or c.lower() in ("fold", "is_fraud_true", "target", "y", "label") or not np.issubdtype(df[c].dtype, np.number):
            continue
        if c == C.TARGET and len(df) == NTR and set(np.unique(df[c].values[:1000])) <= {0, 1}:
            continue  # it's the label, not a prediction
        yield c, df[c].values.astype(float)


def _read(f):
    if f.suffix == ".npz":
        z = np.load(f, allow_pickle=False)
        out = {}
        for k in z.files:
            a = z[k]
            if a.ndim == 1 and a.shape[0] in (NTR, NTE):
                out[(re.sub(r"^(oof|test|tst)_?|_?(oof|test|tst)$", "", k) or "_") + "@" + k] = a.astype(float)
        return out
    if f.suffix == ".npy":
        a = np.load(f, allow_pickle=False)
        if a.ndim == 1:
            return {"_": a}
        return {f"c{j}": a[:, j] for j in range(a.shape[1])} if a.shape[0] in (NTR, NTE) else {}
    if f.suffix == ".csv":
        df = pd.read_csv(f)
    elif f.suffix == ".parquet":
        df = pd.read_parquet(f)
    else:
        return {}
    return dict(_cols(df))


def _stem(name):
    s = name.lower()
    s = re.sub(r"(^|[_\-./])(oof|test|tst|te|pred|preds|predictions|valid|val|sub|submission)(?=[_\-./]|$)", r"\1", s)
    return re.sub(r"[_\-./]+", "_", s).strip("_")


def load_bank(root, y, min_auc=0.90, max_auc=0.957, verbose=True):
    root = Path(root)
    oofs, tests = {}, {}
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.suffix not in (".csv", ".parquet", ".npy", ".npz") or f.stat().st_size < 1e5:
            continue
        try:
            cols = _read(f)
        except Exception as e:  # noqa
            continue
        for c, v in cols.items():
            c = c.split("@")[0]
            key = _stem(str(f.relative_to(root).with_suffix(""))) + ("" if c in ("_", C.TARGET, "pred", "prediction") else "__" + c)
            if len(v) == NTR:
                oofs[key] = v
            elif len(v) == NTE:
                tests[key] = v
    members = {}
    bad = re.compile(r"stack|blend|ensemble|hill|wide|mix|submission|ladder|board|step_|frontier|meta|l2_|level2", re.I)
    for k, o in oofs.items():
        if bad.search(k):  # second-level files may have in-sample label fits -> leak into our stack
            if verbose:
                print(f"  skip {k}: looks like a stack/blend")
            continue
        t = tests.get(k)
        if t is None:
            # fall back: unique test entry whose stem shares the base name
            cand = [tk for tk in tests if tk.split("__")[-1] == k.split("__")[-1] and tk.split("__")[0][:12] == k.split("__")[0][:12]]
            t = tests[cand[0]] if len(cand) == 1 else None
        if t is None or not np.isfinite(o).all() or not np.isfinite(t).all() or np.std(o) == 0:
            continue
        auc = roc_auc_score(y, o)
        if auc < 0.5:
            o, t, auc = -o, -t, 1 - auc
        if not (min_auc <= auc <= max_auc):
            if verbose:
                print(f"  skip {k}: OOF AUC {auc:.5f}")
            continue
        members[k] = (o, t, auc)
    if verbose:
        print(f"{root.name}: {len(oofs)} oof cols, {len(tests)} test cols, {len(members)} paired members")
    return members
