# ================================================================
# AS-PRED V7: stronger prediction from the same dataset
#
# Ideas (all inside nested CV, no leakage):
#   1. Fair tuning: inner 3-fold CV picks top-K and C / tree params.
#   2. Genotype encoding: additive vs one-hot (het + hom) -> lets a
#      linear model learn dominant/recessive effects.
#   3. HLA-haplotype features: products between the top MHC SNPs.
#      The cis "phantom" interactions are NOT epistasis, but they DO
#      carry information on the untyped HLA-B27 haplotype -> useful
#      for prediction. L1 keeps only the useful ones.
#   4. Ensemble: mean of rank-normalised predictions of the best
#      linear model, LightGBM and RandomForest.
#   Comparison: Nadeau-Bengio corrected resampled t-test vs the
#   V6 reference (LightGBM default, top-1000).
#
# Colab:
#   !AS_DATA=snp_dataset_qc_clean.csv python scripts/04_prediction_benchmark.py 2>&1 | tee run_v7.log
#   AS_SMOKE=1 for a quick test.
# ================================================================

import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

SMOKE = os.environ.get("AS_SMOKE", "0") == "1"
DATA = os.environ.get("AS_DATA", "snp_dataset_qc_clean.csv")
OUT = os.environ.get("AS_OUT", "as_v7_outputs")
SEED = 42
REPEATS = 1 if SMOKE else 2
FOLDS = 5
INNER = 3
K_LR = [200, 500, 1000] if not SMOKE else [200, 500]
C_LR = [0.01, 0.05, 0.2] if not SMOKE else [0.05]
K_TREE = [1000, 3000] if not SMOKE else [500]
TREE_GRID = ([dict(num_leaves=7, min_child=20), dict(num_leaves=15, min_child=20),
              dict(num_leaves=31, min_child=50)] if not SMOKE else [dict(num_leaves=15, min_child=20)])
N_MHC_TOP = 30          # top MHC SNPs used for haplotype products (435 pairs)
LD_GROUP_R2 = 0.05
os.makedirs(OUT, exist_ok=True)
T0 = time.time()

# ---------------- data + label-free QC + LD regions ----------------
df = pd.read_csv(DATA)
df = df.drop(columns=[c for c in ["Unnamed: 0"] if c in df.columns])
y = pd.to_numeric(df.pop("y")).values.astype(int)
Xr = df.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
miss = np.isnan(Xr).mean(0)
Xr = np.where(np.isnan(Xr), np.nanmedian(Xr, 0), Xr)
maf = np.minimum(Xr.mean(0) / 2, 1 - Xr.mean(0) / 2)
keep = (miss <= 0.2) & (maf >= 0.01) & (Xr.std(0) > 0)
X = np.clip(np.rint(Xr[:, keep]), 0, 2).astype(np.float32)
names = np.array(df.columns)[keep]
print("Samples %d | SNPs %d | LightGBM %s" % (len(y), X.shape[1], HAS_LGBM))


def ld_groups(X, thr):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
    n, k = Z.shape
    r, c = [], []
    for s in range(0, k, 1000):
        cc = (Z[:, s:s + 1000].T @ Z) / n
        i, j = np.where(cc * cc > thr)
        m = i + s < j
        r.append(i[m] + s); c.append(j[m])
    r, c = np.concatenate(r), np.concatenate(c)
    return connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(k, k)), directed=False)[1]

GROUP = ld_groups(X, LD_GROUP_R2)   # genotypes only -> no label leakage
print("LD regions computed (%.0fs)" % (time.time() - T0))


# ---------------- feature builders ----------------
def rank_snps(Xa, ya):
    s, _ = chi2(Xa, ya)
    return np.argsort(np.nan_to_num(s))[::-1]


def onehot(Xs):
    return np.hstack([(Xs == 1), (Xs == 2)]).astype(np.float32)


def mhc_products(Xs_full, order, n_top):
    """Products of the top MHC SNPs (region of the top-ranked SNP)."""
    lead_group = GROUP[order[0]]
    mhc = [j for j in order if GROUP[j] == lead_group][:n_top]
    a, b = np.triu_indices(len(mhc), 1)
    M = Xs_full[:, mhc]
    return M[:, a] * M[:, b], mhc


def lr(C, penalty="l1"):
    return make_pipeline(StandardScaler(), LogisticRegression(
        penalty=penalty, C=C, solver="liblinear", max_iter=3000))


def gbm(p, seed):
    if HAS_LGBM:
        return LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=p["num_leaves"],
                              min_child_samples=p["min_child"], subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.4, reg_lambda=1.0, random_state=seed, verbose=-1)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          max_leaf_nodes=p["num_leaves"],
                                          min_samples_leaf=p["min_child"], random_state=seed)


def build(kind, Xa, Xb, order, K):
    """Return train/test matrices for a linear feature set."""
    sel = order[:K]
    if kind == "add":
        return Xa[:, sel], Xb[:, sel]
    if kind == "onehot":
        return np.hstack([Xa[:, sel], onehot(Xa[:, sel])]), np.hstack([Xb[:, sel], onehot(Xb[:, sel])])
    if kind == "add+hla":
        Pa, mhc = mhc_products(Xa, order, N_MHC_TOP)
        Pb, _ = mhc_products(Xb, order, N_MHC_TOP)
        return np.hstack([Xa[:, sel], Pa]), np.hstack([Xb[:, sel], Pb])
    if kind == "onehot+hla":
        Pa, _ = mhc_products(Xa, order, N_MHC_TOP)
        Pb, _ = mhc_products(Xb, order, N_MHC_TOP)
        return (np.hstack([Xa[:, sel], onehot(Xa[:, sel]), Pa]),
                np.hstack([Xb[:, sel], onehot(Xb[:, sel]), Pb]))


def tune_linear(kind, Xa, ya, seed):
    best, best_s = None, -1
    for K in K_LR:
        for C in C_LR:
            p = np.zeros(len(ya))
            for i, j in StratifiedKFold(INNER, shuffle=True, random_state=seed).split(Xa, ya):
                o = rank_snps(Xa[i], ya[i])        # selection inside inner fold
                A, B = build(kind, Xa[i], Xa[j], o, K)
                p[j] = lr(C).fit(A, ya[i]).predict_proba(B)[:, 1]
            s = roc_auc_score(ya, p)
            if s > best_s:
                best, best_s = (K, C), s
    return best, best_s


def tune_tree(Xa, ya, seed):
    best, best_s = None, -1
    for K in K_TREE:
        for prm in TREE_GRID:
            p = np.zeros(len(ya))
            for i, j in StratifiedKFold(INNER, shuffle=True, random_state=seed).split(Xa, ya):
                o = rank_snps(Xa[i], ya[i])[:K]
                p[j] = gbm(prm, seed).fit(Xa[i][:, o], ya[i]).predict_proba(Xa[j][:, o])[:, 1]
            s = roc_auc_score(ya, p)
            if s > best_s:
                best, best_s = (K, prm), s
    return best, best_s


def rnorm(p):
    return rankdata(p) / len(p)


# ---------------- nested CV ----------------
rows, chosen = [], []
LIN_KINDS = ["add", "onehot", "add+hla", "onehot+hla"]
for r in range(REPEATS):
    for f, (a, b) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r).split(X, y)):
        t = time.time()
        Xa, Xb, ya, yb = X[a], X[b], y[a], y[b]
        order = rank_snps(Xa, ya)
        seed = SEED + 100 * r + f
        P, inner = {}, {}

        # reference from V6: LightGBM default on top-1000
        ref = (LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.5, random_state=seed, verbose=-1)
               if HAS_LGBM else HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                               random_state=seed))
        P["REF_LightGBM_default"] = ref.fit(Xa[:, order[:1000]], ya).predict_proba(Xb[:, order[:1000]])[:, 1]

        for kind in LIN_KINDS:
            (K, C), s = tune_linear(kind, Xa, ya, seed)
            A, B = build(kind, Xa, Xb, order, K)
            P["LR_" + kind] = lr(C).fit(A, ya).predict_proba(B)[:, 1]
            inner["LR_" + kind] = s
            chosen.append({"Repeat": r + 1, "Fold": f + 1, "Model": "LR_" + kind, "K": K, "C": C, "InnerAUC": s})

        (K, prm), s = tune_tree(Xa, ya, seed)
        P["GBM_tuned"] = gbm(prm, seed).fit(Xa[:, order[:K]], ya).predict_proba(Xb[:, order[:K]])[:, 1]
        inner["GBM_tuned"] = s
        chosen.append({"Repeat": r + 1, "Fold": f + 1, "Model": "GBM_tuned", "K": K, **prm, "InnerAUC": s})

        rf = RandomForestClassifier(n_estimators=800, max_features="sqrt", min_samples_leaf=2,
                                    n_jobs=-1, random_state=seed)
        P["RandomForest"] = rf.fit(Xa[:, order[:1000]], ya).predict_proba(Xb[:, order[:1000]])[:, 1]

        best_lin = max([k for k in inner if k.startswith("LR_")], key=lambda k: inner[k])
        P["ENSEMBLE(bestLR+GBM+RF)"] = (rnorm(P[best_lin]) + rnorm(P["GBM_tuned"]) + rnorm(P["RandomForest"])) / 3
        P["ENSEMBLE(GBM+RF)"] = (rnorm(P["GBM_tuned"]) + rnorm(P["RandomForest"])) / 2

        for k, p in P.items():
            row = {"Repeat": r + 1, "Fold": f + 1, "Model": k,
                   "AUC": roc_auc_score(yb, p), "AUPRC": average_precision_score(yb, p)}
            if not k.startswith("ENSEMBLE"):
                row["Brier"] = brier_score_loss(yb, p)
            rows.append(row)
        print("R%d F%d (%.0fs) | best linear=%s | " % (r + 1, f + 1, time.time() - t, best_lin)
              + " ".join("%s=%.3f" % (k, roc_auc_score(yb, p)) for k, p in P.items()), flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "folds.csv"), index=False)

res = pd.DataFrame(rows)
pd.DataFrame(chosen).to_csv(os.path.join(OUT, "chosen_params.csv"), index=False)
summ = res.groupby("Model")[["AUC", "AUPRC", "Brier"]].agg(["mean", "std"]).sort_values(("AUC", "mean"), ascending=False)
summ.to_csv(os.path.join(OUT, "summary.csv"))
print("\n", summ.round(4))

piv = res.pivot_table(index=["Repeat", "Fold"], columns="Model", values="AUC")
kk, nte = len(piv), len(y) / FOLDS
cmp_rows = []
for m in piv.columns:
    if m == "REF_LightGBM_default":
        continue
    d = (piv[m] - piv["REF_LightGBM_default"]).values
    v = d.var(ddof=1)
    tval = d.mean() / np.sqrt((1 / kk + nte / (len(y) - nte)) * v) if v > 0 else 0
    cmp_rows.append({"Model": m, "DeltaAUC_vs_REF": d.mean(), "Wins": int((d > 0).sum()), "Folds": kk,
                     "Corrected_p": 2 * stats.t.sf(abs(tval), kk - 1)})
cmp_ = pd.DataFrame(cmp_rows).sort_values("DeltaAUC_vs_REF", ascending=False)
cmp_.to_csv(os.path.join(OUT, "comparison_vs_ref.csv"), index=False)
print("\nvs REF_LightGBM_default (Nadeau-Bengio corrected):")
print(cmp_.round(4).to_string(index=False))
print("\nTotal time: %.1f min | outputs in %s" % ((time.time() - T0) / 60, OUT))
