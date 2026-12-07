# ================================================================
# AS-INSIGHTS V8.1: what the data can show beyond AUC (section C uses LightGBM)
#
#   A. Single-SNP association (+PCs), Manhattan plot, known AS loci
#   B. MHC conditional (stepwise) analysis -> independent MHC signals
#   C. Variance explained (liability scale): MHC vs non-MHC vs all,
#      + SHAP (LightGBM pred_contrib) share MHC vs non-MHC
#   D. Clinical utility at a realistic prior: sens/spec, PPV/NPV,
#      decision-curve net benefit: single SNP vs MHC score vs full model
#
# Needs: snp_dataset_qc_clean.csv, snp_annotation.csv (SNP,CHR,POS,GENES,FUNCTION)
# Colab:
#   !AS_DATA=snp_dataset_qc_clean.csv AS_ANN=snp_annotation.csv python scripts/05_association_insights.py 2>&1 | tee run_v8.log
# ================================================================

import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

DATA = os.environ.get("AS_DATA", "snp_dataset_qc_clean.csv")
ANN = os.environ.get("AS_ANN", "snp_annotation.csv")
OUT = os.environ.get("AS_OUT", "as_v8_1_outputs")
SEED = 42
N_PCS = 10
MHC = ("6", 25_000_000, 34_000_000)          # extended MHC, GRCh38
K_PREV = float(os.environ.get("AS_PREVALENCE", "0.005"))   # population prevalence
CLIN_PRIOR = float(os.environ.get("AS_CLIN_PRIOR", "0.10"))  # e.g. chronic back pain clinic
TOP_K = 1000
os.makedirs(OUT, exist_ok=True)

# Approximate GRCh38 positions of classical HLA genes (for labelling only)
HLA_GENES = {"HLA-A": 29.94e6, "HLA-C": 31.27e6, "HLA-B": 31.35e6, "HLA-DRB1": 32.58e6,
             "HLA-DQA1": 32.64e6, "HLA-DQB1": 32.66e6, "HLA-DPA1": 33.07e6, "HLA-DPB1": 33.08e6}

# Published AS susceptibility genes (non-MHC). Verify against the literature
# you cite; edit freely.
KNOWN_AS_GENES = ["IL23R", "ERAP1", "ERAP2", "LNPEP", "RUNX3", "IL12B", "IL6R", "IL1R2",
                  "IL27", "PTGER4", "TBKBP1", "CARD9", "ANTXR2", "TYK2", "ICOSLG", "ZMIZ1",
                  "NKX2-3", "SH2B3", "BACH2", "GPR35", "UBE2E3", "NOS2", "GPR25", "KIF21B",
                  "IL7R", "EOMES", "TNFRSF1A", "LTBR", "HHAT", "GPR65", "IRF5", "FCGR2A",
                  "CDKAL1", "SULT1A1"]


def banner(t):
    print("\n" + "=" * 90 + "\n" + t + "\n" + "=" * 90)


def logit_fit(X, y, n_iter=50):
    beta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        mu = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = mu * (1 - mu) + 1e-10
        H = (X * w[:, None]).T @ X + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    mu = np.clip(1 / (1 + np.exp(-np.clip(X @ beta, -30, 30))), 1e-12, 1 - 1e-12)
    ll = float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))
    w = mu * (1 - mu)
    cov = np.linalg.pinv((X * w[:, None]).T @ X + 1e-6 * np.eye(X.shape[1]))
    return beta, ll, cov


def assoc(y, g, base, ll0=None):
    """y ~ base + g. Returns beta, se, LRT p."""
    if ll0 is None:
        ll0 = logit_fit(base, y)[1]
    b, ll1, c = logit_fit(np.column_stack([base, g]), y)
    lrt = max(2 * (ll1 - ll0), 0)
    return b[-1], np.sqrt(c[-1, -1]), stats.chi2.sf(lrt, 1)


def nearest_hla(pos):
    k = min(HLA_GENES, key=lambda g: abs(HLA_GENES[g] - pos))
    return "%s (%.0f kb)" % (k, abs(HLA_GENES[k] - pos) / 1e3)


def lee_r2_liability(r2_obs, K, P):
    """Lee et al. 2012 Genet Epidemiol: observed-scale R2 in case-control -> liability scale."""
    t = stats.norm.isf(K)
    z = stats.norm.pdf(t)
    m = z / K
    C = K * (1 - K) / z ** 2 * K * (1 - K) / (P * (1 - P))
    theta = m * (P - K) / (1 - K) * (m * (P - K) / (1 - K) - t)
    return r2_obs * C / (1 + r2_obs * theta * C)


# ================================================================
# LOAD
# ================================================================
banner("LOAD")
df = pd.read_csv(DATA)
SEXCOL = next((c for c in ("sex", "Sex", "SEX") if c in df.columns), None)
SEX = None
if SEXCOL is not None:
    _s = df[SEXCOL].astype(str).str.strip().str.lower().map({"1": 1.0, "m": 1.0, "male": 1.0, "2": 0.0, "f": 0.0,
                                                              "female": 0.0, "0": 0.0}).astype(float).values
    SEX = np.where(np.isnan(_s), np.nanmean(_s), _s)
df = df.drop(columns=[c for c in df.columns if c in ("Unnamed: 0", "sex", "Sex", "SEX", "IID", "FID", "ID", "id",
                                                       "sample", "sample_id", "Sample")])
y = pd.to_numeric(df.pop("y")).values.astype(float)
Xr = df.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
miss = np.isnan(Xr).mean(0)
Xr = np.where(np.isnan(Xr), np.nanmedian(Xr, 0), Xr)
maf = np.minimum(Xr.mean(0) / 2, 1 - Xr.mean(0) / 2)
keep = (miss <= 0.2) & (maf >= 0.01) & (Xr.std(0) > 0)
X = np.clip(np.rint(Xr[:, keep]), 0, 2).astype(np.float32)
names = np.array(df.columns)[keep]

ann = pd.read_csv(ANN, dtype={"CHR": str}).drop_duplicates("SNP").set_index("SNP")
info = ann.reindex(names)
info["CHR"] = info["CHR"].fillna("NA").astype(str)
info["POS"] = pd.to_numeric(info["POS"], errors="coerce")
info["GENES"] = info["GENES"].fillna("")
is_mhc = ((info["CHR"] == MHC[0]) & info["POS"].between(MHC[1], MHC[2])).values
print("Samples %d | SNPs %d | annotated %d | MHC SNPs %d | LightGBM %s"
      % (len(y), len(names), info["POS"].notna().sum(), is_mhc.sum(), HAS_LGBM))

Z = X[:, ~is_mhc]
Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
U, S, _ = np.linalg.svd(Z, full_matrices=False)
PC = U[:, :N_PCS] * S[:N_PCS]
BASE = np.column_stack([np.ones(len(y)), PC] + ([SEX] if SEX is not None else []))
if SEX is not None:
    print("Sex added as a covariate (%d males, %d females)" % (int(SEX.sum()), int((1 - SEX).sum())))
LL0 = logit_fit(BASE, y)[1]

# ================================================================
# A. SINGLE-SNP ASSOCIATION
# ================================================================
banner("A | Single-SNP association (additive, adjusted for %d PCs)" % N_PCS)
res = np.array([assoc(y, X[:, j], BASE, LL0) for j in range(X.shape[1])])
A = info.copy()
A["SNP"] = names
A["OR"] = np.exp(res[:, 0])
A["SE"] = res[:, 1]
A["P"] = res[:, 2]
A["MHC"] = is_mhc
A = A.reset_index(drop=True)
A.sort_values("P").to_csv(os.path.join(OUT, "A_association_all.csv"), index=False)

lam_non = np.median(stats.chi2.isf(A.loc[~A.MHC, "P"], 1)) / stats.chi2.ppf(0.5, 1)
bonf = 0.05 / len(A)
print("Genomic inflation (non-MHC SNPs): lambda = %.3f" % lam_non)
print("Bonferroni threshold %.1e | significant: MHC %d, non-MHC %d"
      % (bonf, int(((A.P < bonf) & A.MHC).sum()), int(((A.P < bonf) & ~A.MHC).sum())))
print("\nTop 15 non-MHC SNPs:")
print(A[~A.MHC].nsmallest(15, "P")[["SNP", "CHR", "POS", "GENES", "OR", "P"]].to_string(index=False))

# known loci: best SNP per gene, gene-level Bonferroni
rows = []
for g in KNOWN_AS_GENES:
    m = A["GENES"].str.split(";").apply(lambda L: g in L)
    if m.sum() == 0:
        rows.append({"Gene": g, "nSNPs": 0})
        continue
    best = A[m].nsmallest(1, "P").iloc[0]
    rows.append({"Gene": g, "nSNPs": int(m.sum()), "BestSNP": best.SNP, "OR": best.OR, "P": best.P,
                 "GeneLevelSig": bool(best.P < 0.05 / m.sum())})
K = pd.DataFrame(rows)
K.to_csv(os.path.join(OUT, "A_known_AS_loci.csv"), index=False)
tested = K[K.nSNPs > 0]
print("\nKnown AS loci present: %d / %d | gene-level significant: %d"
      % (len(tested), len(K), int(tested.GeneLevelSig.sum())))
print(tested.sort_values("P").to_string(index=False))

# Manhattan
fig, ax = plt.subplots(figsize=(13, 4))
chrs = [str(c) for c in range(1, 23)] + ["X"]
off, ticks = 0, []
for i, c in enumerate(chrs):
    d = A[A.CHR == c].sort_values("POS")
    if len(d) == 0:
        continue
    ax.scatter(off + d.POS, -np.log10(d.P), s=4, c="#4C72B0" if i % 2 == 0 else "#8FAADC")
    ticks.append((off + d.POS.median(), c))
    off += d.POS.max() + 1e7
ax.axhline(-np.log10(bonf), color="red", lw=0.8, ls="--")
ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([c for _, c in ticks], fontsize=7)
ax.set_ylabel("-log10 P"); ax.set_title("AS association (adjusted for PCs)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "A_manhattan.png"), dpi=150); plt.close()

# ================================================================
# B. MHC CONDITIONAL ANALYSIS
# ================================================================
banner("B | MHC stepwise conditional analysis")
mhc_idx = np.where(is_mhc)[0]
thr = 0.05 / max(len(mhc_idx), 1)
cur, steps = BASE.copy(), []
for step in range(15):
    ll0 = logit_fit(cur, y)[1]
    best = None
    for j in mhc_idx:
        if any(s["idx"] == j for s in steps):
            continue
        b, se, p = assoc(y, X[:, j], cur, ll0)
        if best is None or p < best[3]:
            best = (j, b, se, p)
    j, b, se, p = best
    if p >= thr:
        print("Stop: best remaining p = %.2e >= %.1e" % (p, thr))
        break
    steps.append({"idx": j, "Step": step + 1, "SNP": names[j], "POS": info.POS.iloc[j],
                  "GENES": info.GENES.iloc[j], "NearestHLA": nearest_hla(info.POS.iloc[j]),
                  "OR_conditional": np.exp(b), "P_conditional": p})
    cur = np.column_stack([cur, X[:, j]])
    print("Step %d: %-12s %-28s %-22s OR=%.2f p=%.2e"
          % (step + 1, names[j], info.GENES.iloc[j][:28], nearest_hla(info.POS.iloc[j]), np.exp(b), p))
Bdf = pd.DataFrame(steps).drop(columns="idx", errors="ignore")
Bdf.to_csv(os.path.join(OUT, "B_mhc_conditional.csv"), index=False)
print("Independent MHC signals (Bonferroni within MHC): %d" % len(Bdf))
print("Note: SNP-level signals; classical HLA alleles need HLA imputation to name exactly.")

# ================================================================
# C. VARIANCE EXPLAINED + SHAP
# ================================================================
banner("C | Variance explained on the liability scale (K=%.3f) + SHAP" % K_PREV)


def oof_score(cols, seed=SEED):
    p = np.zeros(len(y))
    Xc = X[:, cols]
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xc, y):
        s, _ = chi2(Xc[a], y[a])
        t = np.argsort(np.nan_to_num(s))[::-1][:TOP_K]
        # V8.1: same learner as V7's GBM_tuned (best calibrated, AUC ~0.90).
        # V8's L1-LogisticRegressionCV was unstable on all SNPs (AUC 0.83 < MHC-only).
        if HAS_LGBM:
            m = LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=15,
                               min_child_samples=20, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.4, reg_lambda=1.0, random_state=seed, verbose=-1)
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                               max_leaf_nodes=15, random_state=seed)
        p[b] = m.fit(Xc[a][:, t], y[a]).predict_proba(Xc[b][:, t])[:, 1]
    return p


P_samp = y.mean()
scores, Crows = {}, []
for lab, cols in [("MHC only", np.where(is_mhc)[0]), ("non-MHC only", np.where(~is_mhc)[0]),
                  ("All SNPs", np.arange(X.shape[1]))]:
    s = oof_score(cols)
    scores[lab] = s
    zs = (np.log(s / (1 - s + 1e-12) + 1e-12))
    zs = (zs - zs.mean()) / zs.std()
    r2o = np.corrcoef(zs, y)[0, 1] ** 2
    r2l = lee_r2_liability(r2o, K_PREV, P_samp)
    Crows.append({"Features": lab, "AUC_oof": roc_auc_score(y, s), "R2_observed": r2o,
                  "R2_liability": r2l})
Cdf = pd.DataFrame(Crows)
Cdf.to_csv(os.path.join(OUT, "C_variance_explained.csv"), index=False)
print(Cdf.round(4).to_string(index=False))
print("(Out-of-fold scores; liability R2 assumes population prevalence K=%.3f.)" % K_PREV)

if HAS_LGBM:
    s, _ = chi2(X, y)
    t = np.argsort(np.nan_to_num(s))[::-1][:TOP_K]
    gbm = LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=15, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.4, random_state=SEED, verbose=-1)
    gbm.fit(X[:, t], y)
    contrib = gbm.predict(X[:, t], pred_contrib=True)[:, :-1]
    imp = np.abs(contrib).mean(0)
    share_mhc = imp[is_mhc[t]].sum() / imp.sum()
    S_ = pd.DataFrame({"SNP": names[t], "GENES": info.GENES.values[t], "MHC": is_mhc[t],
                       "MeanAbsSHAP": imp}).sort_values("MeanAbsSHAP", ascending=False)
    S_.to_csv(os.path.join(OUT, "C_shap_importance.csv"), index=False)
    print("\nSHAP (LightGBM, descriptive, fit on all data): MHC share of importance = %.1f%%"
          % (100 * share_mhc))
    print(S_.head(15).to_string(index=False))

# ================================================================
# D. CLINICAL UTILITY
# ================================================================
banner("D | Clinical utility at prior = %.0f%%" % (100 * CLIN_PRIOR))
single = np.zeros(len(y))
for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
    s, _ = chi2(X[a][:, is_mhc], y[a])
    j = np.where(is_mhc)[0][int(np.nanargmax(s))]
    m = LogisticRegression().fit(X[a][:, [j]], y[a])
    single[b] = m.predict_proba(X[b][:, [j]])[:, 1]
models = {"Best single MHC SNP": single, "MHC score": scores["MHC only"], "Full model": scores["All SNPs"]}


def to_prior(p, prior):
    """Case-control (50:50) probability -> probability at a clinical prior (Bayes)."""
    lr_ = (p / (1 - p + 1e-12)) / (P_samp / (1 - P_samp))
    o = lr_ * prior / (1 - prior)
    return o / (1 + o)


Drows = []
for name, p in models.items():
    fpr, tpr, thr_ = roc_curve(y, p)
    for target in (0.90, 0.95):
        i = np.argmax(tpr >= target)
        se_, sp_ = tpr[i], 1 - fpr[i]
        ppv = se_ * CLIN_PRIOR / (se_ * CLIN_PRIOR + (1 - sp_) * (1 - CLIN_PRIOR))
        npv = sp_ * (1 - CLIN_PRIOR) / (sp_ * (1 - CLIN_PRIOR) + (1 - se_) * CLIN_PRIOR)
        Drows.append({"Model": name, "AUC": roc_auc_score(y, p), "Sensitivity": se_,
                      "Specificity": sp_, "PPV@prior": ppv, "NPV@prior": npv})
Ddf = pd.DataFrame(Drows)
pd.DataFrame({"y": y, **{k: v for k, v in models.items()}}).to_csv(os.path.join(OUT, "D_oof_scores.csv"), index=False)
Ddf.to_csv(os.path.join(OUT, "D_clinical_utility.csv"), index=False)
print(Ddf.round(3).to_string(index=False))

pts = np.linspace(0.02, 0.5, 49)
plt.figure(figsize=(6, 4.5))
for name, p in models.items():
    q = to_prior(p, CLIN_PRIOR)
    nb = []
    for pt in pts:
        pos = q >= pt
        se_, fp_ = pos[y == 1].mean(), pos[y == 0].mean()
        nb.append(se_ * CLIN_PRIOR - fp_ * (1 - CLIN_PRIOR) * pt / (1 - pt))
    plt.plot(pts, nb, label=name)
plt.plot(pts, CLIN_PRIOR - (1 - CLIN_PRIOR) * pts / (1 - pts), "k--", lw=0.8, label="Treat all")
plt.axhline(0, color="grey", lw=0.8, label="Treat none")
plt.ylim(-0.02, CLIN_PRIOR + 0.01); plt.xlabel("Threshold probability"); plt.ylabel("Net benefit")
plt.title("Decision curve (prior %.0f%%)" % (100 * CLIN_PRIOR)); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "D_decision_curve.png"), dpi=150); plt.close()
print("\nPlots: A_manhattan.png, D_decision_curve.png | all tables in", OUT)
