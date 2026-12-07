# ================================================================
# AS-EPI V6: hypothesis-driven epistasis + honest prediction benchmark
#
#   Step 0  QC + LD regions (MHC = LD region of the lead SNP)
#   Step 1  Sanity checks: ancestry/batch PCs, non-MHC-only model
#   Step 2  B27 proxy: (a) lead-SNP risk-allele carrier
#                      (b) MHC score (elastic-net on MHC SNPs, out-of-fold)
#   Step 3  Positive control: B27proxy x ERAP1 (Evans et al. 2011)
#           LRT for interaction + ORs stratified by B27 proxy
#   Step 4  Scan: B27proxy x every non-MHC SNP, discovery / replication
#   Step 5  Prediction: repeated CV, B27-only vs EN-LR vs EN-LR+B27xERAP1
#           vs LightGBM vs RF, corrected resampled t-test (Nadeau-Bengio)
#
# Usage (Colab):
#   !AS_DATA=snp_dataset_qc_clean.csv python scripts/03_hlab27_erap1.py 2>&1 | tee run_v6.log
#   AS_SMOKE=1 for a fast run.
# ================================================================

import os, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

SMOKE = os.environ.get("AS_SMOKE", "0") == "1"
DATA = os.environ.get("AS_DATA", "snp_dataset_qc_clean.csv")
OUT = os.environ.get("AS_OUT", "as_v6_outputs")
TARGET, ID_COL = "y", "Unnamed: 0"
SEED = 42

LEAD_SNP = os.environ.get("AS_LEAD", "rs3915971")
ERAP1_SNPS = ["rs30187", "rs27044", "rs10050860", "rs17482078", "rs2287987"]

MISSING_MAX, MAF_MIN = 0.20, 0.01
LD_GROUP_R2 = 0.05
N_PCS = 10
SCAN_FDR = 0.10
CV_REPEATS = 1 if SMOKE else 3
CV_FOLDS = 5
TOP_K_PRED = 300 if SMOKE else 1000

os.makedirs(OUT, exist_ok=True)
rng = np.random.RandomState(SEED)


def banner(t):
    print("\n" + "=" * 90 + "\n" + t + "\n" + "=" * 90)


# ================================================================
# HELPERS
# ================================================================

def logit_fit(X, y, n_iter=50, ridge=1e-6):
    """Plain logistic regression by IRLS. Returns beta, loglik, cov."""
    X = np.asarray(X, float)
    beta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu) + 1e-10
        H = (X * w[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    eta = np.clip(X @ beta, -30, 30)
    mu = np.clip(1 / (1 + np.exp(-eta)), 1e-12, 1 - 1e-12)
    ll = float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))
    w = mu * (1 - mu)
    H = (X * w[:, None]).T @ X + ridge * np.eye(X.shape[1])
    cov = np.linalg.pinv(H)
    return beta, ll, cov


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1)
    return out


def ld_groups(X, names, r2_thr):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
    n, k = Z.shape
    rows, cols = [], []
    for s0 in range(0, k, 1000):
        c = (Z[:, s0:s0 + 1000].T @ Z) / n
        i, j = np.where(c * c > r2_thr)
        keep = i + s0 < j
        rows.append(i[keep] + s0)
        cols.append(j[keep])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(k, k))
    _, lab = connected_components(g, directed=False)
    return lab


def pcs(X, k):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    return U[:, :k] * S[:k]


def risk_carrier(g, y):
    """Carrier (>=1 copy) of the allele that increases risk."""
    if np.corrcoef(g, y)[0, 1] < 0:
        g = 2 - g
    return (g >= 1).astype(float), g


def en_lr(C=0.05, seed=SEED):
    return make_pipeline(StandardScaler(), LogisticRegression(
        penalty="elasticnet", solver="saga", l1_ratio=0.5, C=C,
        max_iter=3000, random_state=seed))


def cv_auc(X, y, make_model, seed=SEED, folds=5):
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        p[b] = make_model().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    return roc_auc_score(y, p), p


def interaction_test(y, B, S, cov):
    """LRT (1 df) for B x S in y ~ B + S + B*S + cov. Additive S coding."""
    one = np.ones((len(y), 1))
    X0 = np.column_stack([one, B, S, cov])
    X1 = np.column_stack([X0, B * S])
    _, ll0, _ = logit_fit(X0, y)
    b1, ll1, c1 = logit_fit(X1, y)
    lrt = max(2 * (ll1 - ll0), 0.0)
    return float(b1[-1]), float(np.sqrt(c1[-1, -1])), lrt, float(stats.chi2.sf(lrt, 1))


def stratified_or(y, B, S, cov):
    out = {}
    for lab, m in (("B27proxy+", B == 1), ("B27proxy-", B == 0)):
        X = np.column_stack([np.ones(m.sum()), S[m], cov[m]])
        b, _, c = logit_fit(X, y[m])
        se = np.sqrt(c[1, 1])
        out[lab] = (float(np.exp(b[1])), float(2 * stats.norm.sf(abs(b[1] / se))), int(m.sum()))
    return out


# ================================================================
# LOAD + QC
# ================================================================

banner("STEP 0 | Load, QC, LD regions")
df = pd.read_csv(DATA)
if ID_COL in df.columns:
    df = df.drop(columns=[ID_COL])
y = pd.to_numeric(df.pop(TARGET)).values.astype(int)
Xdf = df.apply(pd.to_numeric, errors="coerce")
names_all = Xdf.columns.tolist()
Xraw = Xdf.values.astype(np.float32)

# QC uses genotypes only (no labels) -> safe to do on all samples
miss = np.isnan(Xraw).mean(0)
med = np.nanmedian(Xraw, 0)
Ximp = np.where(np.isnan(Xraw), med, Xraw)
af = Ximp.mean(0) / 2
maf = np.minimum(af, 1 - af)
keep = (miss <= MISSING_MAX) & (maf >= MAF_MIN) & (Ximp.std(0) > 0)
X = Ximp[:, keep].astype(np.float32)
names = [n for n, k in zip(names_all, keep) if k]
idx = {n: i for i, n in enumerate(names)}
print("Samples %d | cases %d | SNPs after QC %d / %d"
      % (len(y), y.sum(), X.shape[1], len(names_all)))

lab = ld_groups(X, names, LD_GROUP_R2)
if LEAD_SNP not in idx:
    sc, _ = chi2(X, y)
    LEAD_SNP = names[int(np.nanargmax(sc))]
    print("Lead SNP not found; using top CHI2 SNP:", LEAD_SNP)
mhc_mask = lab == lab[idx[LEAD_SNP]]
print("Lead SNP: %s | its LD region ('MHC') has %d SNPs" % (LEAD_SNP, mhc_mask.sum()))

erap = [s for s in ERAP1_SNPS if s in idx]
print("ERAP1 SNPs available:", erap)
for s in erap:
    if mhc_mask[idx[s]]:
        print("  WARNING: %s falls in the lead's LD region - check LD threshold" % s)

# ================================================================
# STEP 1: SANITY CHECKS
# ================================================================

banner("STEP 1 | Sanity checks (population structure / batch)")
nonmhc = ~mhc_mask
P = pcs(X[:, nonmhc], N_PCS)
auc_pc, _ = cv_auc(P, y, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))
print("AUC of %d genotype PCs alone (non-MHC SNPs): %.3f" % (N_PCS, auc_pc))
for i in range(min(5, N_PCS)):
    print("  PC%d vs status: p = %.2e" % (i + 1, stats.mannwhitneyu(P[y == 1, i], P[y == 0, i]).pvalue))
if auc_pc > 0.60:
    print("  -> PCs separate cases/controls: likely ancestry or batch differences.\n"
          "     PCs are used as covariates in all association tests below.")
else:
    print("  -> No strong structure signal.")

# selection inside CV to avoid leakage
def _nonmhc_model_auc():
    p = np.zeros(len(y))
    Xa = X[:, nonmhc]
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xa, y):
        s, _ = chi2(Xa[a], y[a])
        t = np.argsort(np.nan_to_num(s))[::-1][:TOP_K_PRED]
        p[b] = en_lr().fit(Xa[a][:, t], y[a]).predict_proba(Xa[b][:, t])[:, 1]
    return roc_auc_score(y, p)
auc_non = _nonmhc_model_auc()
print("AUC of EN-LR on non-MHC SNPs only (selection inside CV): %.3f" % auc_non)
print("  (real non-HLA polygenic signal exists in AS; compare with the PC AUC)")

# ================================================================
# STEP 2: B27 PROXIES
# ================================================================

banner("STEP 2 | B27 proxies")
B_lead, g_lead = risk_carrier(X[:, idx[LEAD_SNP]], y)
print("Proxy A = carrier of %s risk allele | carriers: %.1f%% of controls, %.1f%% of cases"
      % (LEAD_SNP, 100 * B_lead[y == 0].mean(), 100 * B_lead[y == 1].mean()))
print("  AUC of proxy A alone: %.3f  (published HLA-B27 test alone: ~0.87)"
      % roc_auc_score(y, g_lead))

Xm = X[:, mhc_mask]
auc_mhc, p_mhc = cv_auc(Xm, y, lambda: en_lr(C=0.05))
B_mhc = (p_mhc >= np.median(p_mhc)).astype(float)
print("Proxy B = out-of-fold MHC elastic-net score (split at median) | score AUC: %.3f" % auc_mhc)
proxies = {"A_leadSNP": B_lead, "B_MHCscore": B_mhc}

# ================================================================
# STEP 3: POSITIVE CONTROL  B27 x ERAP1
# ================================================================

banner("STEP 3 | Positive control: B27 proxy x ERAP1 (Evans et al. 2011)")
rows = []
for pname, B in proxies.items():
    for s in erap:
        S = X[:, idx[s]].astype(float)
        beta, se, lrt, p = interaction_test(y, B, S, P)
        st = stratified_or(y, B, S, P)
        rows.append({"Proxy": pname, "SNP": s, "IntBeta": beta, "IntSE": se, "LRT": lrt,
                     "P_int": p,
                     "OR_in_B27+": st["B27proxy+"][0], "P_in_B27+": st["B27proxy+"][1],
                     "OR_in_B27-": st["B27proxy-"][0], "P_in_B27-": st["B27proxy-"][1]})
ctrl = pd.DataFrame(rows)
ctrl.to_csv(os.path.join(OUT, "positive_control_ERAP1.csv"), index=False)
with pd.option_context("display.width", 200):
    print(ctrl.round(4).to_string(index=False))
print("\nExpected if the proxy captures B27: ERAP1 effect present in B27+ "
      "and absent in B27-, interaction p small.")

# ================================================================
# STEP 4: SCAN  B27 proxy x every non-MHC SNP (discovery/replication)
# ================================================================

banner("STEP 4 | Scan: B27 proxy x non-MHC SNPs (discovery / replication)")
B_scan = B_lead
i_disc, i_rep = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=SEED)
cand = np.where(nonmhc)[0]
if SMOKE:
    cand = cand[:300]

def scan(rows_idx):
    yy, BB, CC = y[rows_idx], B_scan[rows_idx], P[rows_idx]
    out = np.zeros((len(cand), 3))
    for t, j in enumerate(cand):
        S = X[rows_idx, j].astype(float)
        if S.std() == 0:
            out[t] = (0, 0, 1)
            continue
        b, se, lrt, p = interaction_test(yy, BB, S, CC)
        out[t] = (b, lrt, p)
    return out

print("Scanning %d SNPs in discovery half (n=%d)..." % (len(cand), len(i_disc)))
d = scan(i_disc)
q = bh(d[:, 2])
hits = np.where(q < SCAN_FDR)[0]
top = np.argsort(d[:, 2])[:20]
print("Discovery: p<1e-4: %d | BH q<%.2f: %d" % (int(np.sum(d[:, 2] < 1e-4)), SCAN_FDR, len(hits)))

test_set = np.union1d(hits, top)
rep_rows = []
yy, BB, CC = y[i_rep], B_scan[i_rep], P[i_rep]
for t in test_set:
    j = cand[t]
    b, se, lrt, p = interaction_test(yy, BB, X[i_rep, j].astype(float), CC)
    rep_rows.append({"SNP": names[j], "Disc_beta": d[t, 0], "Disc_P": d[t, 2], "Disc_Q": q[t],
                     "Rep_beta": b, "Rep_P": p,
                     "Replicated": bool(p < 0.05 / max(len(test_set), 1) and np.sign(b) == np.sign(d[t, 0])),
                     "Nominal_rep": bool(p < 0.05 and np.sign(b) == np.sign(d[t, 0]))})
rep = pd.DataFrame(rep_rows).sort_values("Disc_P")
rep.to_csv(os.path.join(OUT, "scan_B27_x_SNP_replication.csv"), index=False)
pd.DataFrame({"SNP": [names[j] for j in cand], "Beta": d[:, 0], "LRT": d[:, 1],
              "P": d[:, 2], "Q": q}).sort_values("P").to_csv(
    os.path.join(OUT, "scan_B27_x_SNP_discovery_all.csv"), index=False)
print(rep.head(20).round(5).to_string(index=False))
print("\nReplicated (Bonferroni over tested set, same direction): %d"
      % int(rep["Replicated"].sum()))
lam = np.median(stats.chi2.isf(d[:, 2], 1)) / stats.chi2.ppf(0.5, 1)
print("Genomic inflation of the interaction scan (lambda): %.3f  (~1.0 = well calibrated)" % lam)

# ================================================================
# STEP 5: PREDICTION BENCHMARK
# ================================================================

banner("STEP 5 | Prediction benchmark (%d x %d CV)" % (CV_REPEATS, CV_FOLDS))
res = []
erap_cols = [idx[s] for s in erap]
for r in range(CV_REPEATS):
    for f, (a, b) in enumerate(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED + r).split(X, y)):
        Xa, Xb, ya, yb = X[a], X[b], y[a], y[b]
        s, _ = chi2(Xa, ya)
        sel = np.argsort(np.nan_to_num(s))[::-1][:TOP_K_PRED]
        lead_j = sel[0]
        Ba, ga = risk_carrier(Xa[:, lead_j], ya)
        flip = np.corrcoef(Xa[:, lead_j], ya)[0, 1] < 0
        gb = 2 - Xb[:, lead_j] if flip else Xb[:, lead_j]
        Bb = (gb >= 1).astype(float)

        preds = {}
        m = LogisticRegression(max_iter=1000).fit(ga[:, None], ya)
        preds["B27proxy_only"] = m.predict_proba(gb[:, None])[:, 1]

        m = en_lr(seed=SEED + r).fit(Xa[:, sel], ya)
        preds["EN-LR"] = m.predict_proba(Xb[:, sel])[:, 1]

        Ia = Ba[:, None] * Xa[:, erap_cols]
        Ib = Bb[:, None] * Xb[:, erap_cols]
        m = en_lr(seed=SEED + r).fit(np.hstack([Xa[:, sel], Ia]), ya)
        preds["EN-LR+B27xERAP1"] = m.predict_proba(np.hstack([Xb[:, sel], Ib]))[:, 1]

        gbm = (LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                              random_state=SEED + r, verbose=-1)
               if HAS_LGBM else HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                               random_state=SEED + r))
        preds["LightGBM" if HAS_LGBM else "HistGB"] = gbm.fit(Xa[:, sel], ya).predict_proba(Xb[:, sel])[:, 1]

        rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1,
                                    random_state=SEED + r)
        preds["RandomForest"] = rf.fit(Xa[:, sel], ya).predict_proba(Xb[:, sel])[:, 1]

        for k, p in preds.items():
            res.append({"Repeat": r + 1, "Fold": f + 1, "Model": k,
                        "AUC": roc_auc_score(yb, p), "AUPRC": average_precision_score(yb, p),
                        "Brier": brier_score_loss(yb, p)})
        print("R%d F%d | " % (r + 1, f + 1) + " ".join(
            "%s=%.3f" % (k, roc_auc_score(yb, p)) for k, p in preds.items()))

res = pd.DataFrame(res)
res.to_csv(os.path.join(OUT, "prediction_folds.csv"), index=False)
summ = res.groupby("Model")[["AUC", "AUPRC", "Brier"]].agg(["mean", "std"]).sort_values(("AUC", "mean"), ascending=False)
print("\n", summ.round(4))

# Nadeau-Bengio corrected resampled t-test vs EN-LR
piv = res.pivot_table(index=["Repeat", "Fold"], columns="Model", values="AUC")
n_test = len(y) / CV_FOLDS
n_train = len(y) - n_test
kk = len(piv)
rows = []
for mname in piv.columns:
    if mname == "EN-LR":
        continue
    dd = (piv[mname] - piv["EN-LR"]).values
    var = dd.var(ddof=1)
    t = dd.mean() / np.sqrt((1 / kk + n_test / n_train) * var) if var > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), kk - 1)
    rows.append({"Model": mname, "vs": "EN-LR", "MeanDeltaAUC": dd.mean(),
                 "Wins": int((dd > 0).sum()), "Folds": kk, "Corrected_t_p": p})
cmp_ = pd.DataFrame(rows).sort_values("MeanDeltaAUC", ascending=False)
cmp_.to_csv(os.path.join(OUT, "prediction_comparison.csv"), index=False)
print("\nCorrected resampled t-test (Nadeau & Bengio) vs EN-LR:")
print(cmp_.round(4).to_string(index=False))

json.dump({"lead": LEAD_SNP, "mhc_region_size": int(mhc_mask.sum()), "pc_auc": auc_pc,
           "nonmhc_auc": auc_non, "lambda_scan": float(lam)},
          open(os.path.join(OUT, "summary.json"), "w"), indent=2)
print("\nOutputs saved to", OUT)
