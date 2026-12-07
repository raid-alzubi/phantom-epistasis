# ================================================================
# PITFALLS ABLATION: how much do common ML mistakes inflate AUC
# on SNP case-control data?  (same outer splits for every protocol)
#
#   P0 Correct            : QC'd autosomal data, CHI2 selection INSIDE each fold
#   P1 Leaky selection    : CHI2 top-K chosen on ALL samples, then CV
#   P2 Leaky + random y   : P1 on permuted labels (true AUC = 0.5)
#   P3 Correct + random y : P0 on permuted labels (sanity, should be ~0.5)
#   P4 Test-set tuning    : best of several GBM configs chosen by TEST AUC
#   P5 Untuned baseline   : LR with fixed C vs LR tuned by inner CV
#                           (shows how an unfair baseline exaggerates gains)
#   P6 No HWE/X QC        : P0 on the raw file (if AS_DATA_RAW is given)
#
# Colab:
#   !AS_DATA=snp_dataset_autosomal_clean.csv AS_DATA_RAW=snp_dataset_qc_clean.csv \
#     python scripts/06_pitfalls_ablation.py 2>&1 | tee run_pitfalls.log
# ================================================================

import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

DATA = os.environ.get("AS_DATA", "snp_dataset_autosomal_clean.csv")
RAW = os.environ.get("AS_DATA_RAW", "")
OUT = os.environ.get("AS_OUT", "pitfalls_outputs")
SMOKE = os.environ.get("AS_SMOKE", "0") == "1"
SEED, FOLDS = 42, 5
REPEATS = 1 if SMOKE else 2
K = 1000
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def load(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in ["Unnamed: 0"] if c in df.columns])
    y = pd.to_numeric(df.pop("y")).values.astype(int)
    X = df.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    miss = np.isnan(X).mean(0)
    X = np.where(np.isnan(X), np.nanmedian(X, 0), X)
    maf = np.minimum(X.mean(0) / 2, 1 - X.mean(0) / 2)
    keep = (miss <= 0.2) & (maf >= 0.01) & (X.std(0) > 0)
    return np.clip(np.rint(X[:, keep]), 0, 2).astype(np.float32), y


def gbm(seed, leaves=15, lr=0.05, n=300, col=0.5):
    if HAS_LGBM:
        return LGBMClassifier(n_estimators=n, learning_rate=lr, num_leaves=leaves, subsample=0.8,
                              subsample_freq=1, colsample_bytree=col, random_state=seed, verbose=-1)
    return HistGradientBoostingClassifier(max_iter=n, learning_rate=lr, max_leaf_nodes=leaves,
                                          random_state=seed)


def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", C=C, solver="liblinear",
                                                              max_iter=3000))


def topk(X, y, k):
    s, _ = chi2(X, y)
    return np.argsort(np.nan_to_num(s))[::-1][:k]


def splits(y):
    for r in range(REPEATS):
        for f, (a, b) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r).split(np.zeros(len(y)), y)):
            yield r, f, a, b


def protocol_correct(X, y, model_fn):
    out = []
    for r, f, a, b in splits(y):
        t = topk(X[a], y[a], K)
        out.append(roc_auc_score(y[b], model_fn(SEED + r).fit(X[a][:, t], y[a]).predict_proba(X[b][:, t])[:, 1]))
    return out


def protocol_leaky(X, y, model_fn):
    t = topk(X, y, K)                       # <-- uses test samples' labels
    out = []
    for r, f, a, b in splits(y):
        out.append(roc_auc_score(y[b], model_fn(SEED + r).fit(X[a][:, t], y[a]).predict_proba(X[b][:, t])[:, 1]))
    return out


GBM_GRID = [dict(leaves=7, lr=0.05, n=300, col=0.5), dict(leaves=15, lr=0.05, n=300, col=0.5),
            dict(leaves=31, lr=0.05, n=300, col=0.5), dict(leaves=15, lr=0.03, n=600, col=0.3),
            dict(leaves=7, lr=0.1, n=200, col=0.8), dict(leaves=63, lr=0.03, n=400, col=0.3)]
if SMOKE:
    GBM_GRID = GBM_GRID[:3]


def protocol_test_tuning(X, y):
    best, nested = [], []
    for r, f, a, b in splits(y):
        t = topk(X[a], y[a], K)
        aucs = [roc_auc_score(y[b], gbm(SEED + r, **g).fit(X[a][:, t], y[a]).predict_proba(X[b][:, t])[:, 1])
                for g in GBM_GRID]
        best.append(max(aucs))                       # <-- picked by test AUC
        # honest counterpart: choose config by inner CV, evaluate once
        inner = []
        for g in GBM_GRID:
            p = np.zeros(len(a))
            for i, j in StratifiedKFold(3, shuffle=True, random_state=SEED).split(X[a], y[a]):
                ti = topk(X[a][i], y[a][i], K)
                p[j] = gbm(SEED, **g).fit(X[a][i][:, ti], y[a][i]).predict_proba(X[a][j][:, ti])[:, 1]
            inner.append(roc_auc_score(y[a], p))
        nested.append(aucs[int(np.argmax(inner))])
    return best, nested


def protocol_lr_tuned(X, y):
    out = []
    for r, f, a, b in splits(y):
        best, bs = None, -1
        for k in (200, 500, 1000):
            for C in (0.01, 0.05, 0.2):
                p = np.zeros(len(a))
                for i, j in StratifiedKFold(3, shuffle=True, random_state=SEED).split(X[a], y[a]):
                    ti = topk(X[a][i], y[a][i], k)
                    p[j] = lr(C).fit(X[a][i][:, ti], y[a][i]).predict_proba(X[a][j][:, ti])[:, 1]
                s = roc_auc_score(y[a], p)
                if s > bs:
                    best, bs = (k, C), s
        t = topk(X[a], y[a], best[0])
        out.append(roc_auc_score(y[b], lr(best[1]).fit(X[a][:, t], y[a]).predict_proba(X[b][:, t])[:, 1]))
    return out


X, y = load(DATA)
yperm = np.random.RandomState(SEED).permutation(y)
print("Data %s | samples %d | SNPs %d | LightGBM %s" % (DATA, len(y), X.shape[1], HAS_LGBM))

R = {}
R["P0 Correct (GBM, selection inside CV)"] = protocol_correct(X, y, gbm)
print("P0 done (%.0fs)" % (time.time() - T0), flush=True)
R["P1 Leaky feature selection (GBM)"] = protocol_leaky(X, y, gbm)
R["P2 Leaky selection, RANDOM labels"] = protocol_leaky(X, yperm, gbm)
R["P3 Correct, RANDOM labels"] = protocol_correct(X, yperm, gbm)
print("P1-P3 done (%.0fs)" % (time.time() - T0), flush=True)
best, nested = protocol_test_tuning(X, y)
R["P4 Test-set tuning (best of %d configs by test AUC)" % len(GBM_GRID)] = best
R["P4' Honest tuning (inner CV) same configs"] = nested
print("P4 done (%.0fs)" % (time.time() - T0), flush=True)
R["P5 Untuned LR baseline (C=0.05, K=1000)"] = protocol_correct(X, y, lambda s: lr(0.05))
R["P5' Tuned LR (inner CV over K, C)"] = protocol_lr_tuned(X, y)
print("P5 done (%.0fs)" % (time.time() - T0), flush=True)
if RAW and os.path.exists(RAW):
    Xr, yr = load(RAW)
    R["P6 No HWE / X-chromosome QC (raw file)"] = protocol_correct(Xr, yr, gbm)
    print("P6 done (%.0fs)" % (time.time() - T0), flush=True)

ref = np.array(R["P0 Correct (GBM, selection inside CV)"])
rows = []
for k, v in R.items():
    v = np.array(v)
    rows.append({"Protocol": k, "AUC_mean": v.mean(), "AUC_sd": v.std(ddof=1),
                 "Delta_vs_P0": v.mean() - ref.mean() if "RANDOM" not in k else np.nan,
                 "Delta_vs_chance": v.mean() - 0.5 if "RANDOM" in k else np.nan})
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT, "pitfalls_summary.csv"), index=False)
pd.DataFrame({k: pd.Series(v) for k, v in R.items()}).to_csv(os.path.join(OUT, "pitfalls_folds.csv"), index=False)
with pd.option_context("display.width", 200, "display.max_colwidth", 60):
    print("\n", T.round(4).to_string(index=False))
gap_untuned = np.mean(R["P0 Correct (GBM, selection inside CV)"]) - np.mean(R["P5 Untuned LR baseline (C=0.05, K=1000)"])
gap_tuned = np.mean(R["P0 Correct (GBM, selection inside CV)"]) - np.mean(R["P5' Tuned LR (inner CV over K, C)"])
print("\nApparent GBM advantage over LR: untuned baseline %+.4f vs tuned baseline %+.4f" % (gap_untuned, gap_tuned))
print("Total %.1f min | outputs in %s" % ((time.time() - T0) / 60, OUT))
