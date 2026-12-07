# ================================================================
# 13_real_conditioning.py : real-data analyses requested in revision
#
#   A. Filter x method on the AS data (concern 1, 2): for plain top-200 and
#      region-capped candidates, the 4-df/1-df tests and the M4/M6 rankings
#      under {none, LD graph, distance 1/5/10 Mb, trans-only}; composition of
#      selected and top-10 pairs (MHC-MHC / other cis / trans).
#   B. Is the "phantom" label supported? (concern 10) All candidate MHC-MHC
#      pairs (plain run) are re-tested at the individual level
#        (i)  no covariates         (ii) 10 PCs
#        (iii) 10 PCs + the MHC conditional signals (pairs containing a signal SNP excluded)
#      If the MHC-MHC interactions vanish after conditioning, they are explained
#      by the marginal MHC signals.
#   C. ERAP1 x MHC (positive-control attempt, concern 6): every ERAP1 SNP x each
#      MHC conditional signal, individual-level 1-df and 4-df tests adjusted for
#      10 PCs and the remaining MHC signals.
#   D. Covariate-adjusted genome-wide trans scan (M7) with region-capped candidates.
#   E. Data-quality sensitivity (concern 9): SNPs with zero missing calls in both
#      groups; lambda (non-MHC, PC-adjusted) and out-of-fold MHC liability R2
#      (L1 logistic regression, same Lee transformation) for all SNPs vs that subset.
#
# Inputs: data/snp_dataset_autosomal_clean.csv, data/snp_annotation.csv
# Outputs: outputs/real_conditioning/*.csv
#   !python scripts/13_real_conditioning.py 2>&1 | tee logs/13_real_conditioning.log
# ================================================================
import os, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from phantomepi import epi_methods as em
from phantomepi import indiv as iv

warnings.filterwarnings("ignore")
DATA = os.environ.get("AS_DATA", "data/snp_dataset_autosomal_clean.csv")
ANN = os.environ.get("AS_ANN", "data/snp_annotation.csv")
OUT = os.environ.get("REAL_OUT", "outputs/real_conditioning")
PREV = float(os.environ.get("AS_PREVALENCE", "0.005"))
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
rng = np.random.RandomState(42)


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


X, y, names = iv.load_genotypes(DATA)
CHR, POS = iv.load_annotation(ANN, names)
ann = pd.read_csv(ANN, dtype={"CHR": str}).drop_duplicates("SNP").set_index("SNP").reindex(names)
GENES = np.array([str(g) for g in ann["GENES"].fillna("")], dtype=object)
n, p = X.shape
name_to_idx = {s: k for k, s in enumerate(names)}
mhc = iv.mhc_mask(CHR, POS)
mhc_idx = np.where(mhc)[0]
PCS = iv.principal_components(X, 10, ~mhc)
SEX = iv.load_sex(DATA)
if SEX is not None:                       # sex enters every covariate set below together with the PCs
    PCS = np.column_stack([PCS, SEX])
    print("Sex column found: %d males, %d females; added as a covariate" % (int(SEX.sum()), int((1 - SEX).sum())))
groups = em.ld_groups(X, 0.05)
log("samples %d | SNPs %d | MHC %d" % (n, p, mhc.sum()))

# MHC conditional signals (score tests; threshold 0.05 / n_MHC)
sig = iv.stepwise_signals(X[:, mhc_idx], y, np.column_stack([np.ones(n), PCS]), 0.05 / len(mhc_idx), 10)
SIG = [mhc_idx[j] for j, _ in sig]
pd.DataFrame([{"Step": k + 1, "SNP": names[mhc_idx[j]], "POS": POS[mhc_idx[j]], "Gene": GENES[mhc_idx[j]],
               "p_score": pv} for k, (j, pv) in enumerate(sig)]).to_csv(os.path.join(OUT, "mhc_signals_score.csv"), index=False)
log("MHC conditional signals: %s" % ", ".join(names[SIG]))


def pair_class(cand, ia, ib):
    c, q = CHR[cand], POS[cand]
    mm = mhc[cand][ia] & mhc[cand][ib]
    cis = (c[ia] == c[ib]) & (np.abs(q[ia] - q[ib]) < 5e6)
    return np.where(mm, "MHC-MHC", np.where(cis, "other cis", "trans"))


# ------------------------------------------------------------------ A. filter x method
s_, _ = chi2(X, y)
order = np.argsort(np.nan_to_num(s_))[::-1]
A_rows, runs = [], {}
for run, cap in (("plain", 0), ("capped", 20)):
    cand = em.select_candidates(order, groups, 200, cap)
    Gc = X[:, cand]
    ia, ib, tot, pos, valid = em.prepare_pairs(Gc, y)
    cls = pair_class(cand, ia, ib)
    v = np.where(valid)[0]
    p4, p1 = np.ones(len(ia)), np.ones(len(ia))
    p4[v] = em.lrt_4df(tot[v], pos[v]); p1[v] = em.lrt_1df(tot[v], pos[v])
    rk = {"M4": em.m4_tree(Gc, y, ia, ib)[0]}
    if em.HAS_XGB:
        rk["M6"] = em.m6_shap(Gc, y, ia, ib, rng)[0]
    masks = iv.pair_filters(cand, ia, ib, CHR, POS, groups)
    for fname, fm in masks.items():
        for tname, pv in (("4df", p4), ("1df", p1)):
            idx = np.where(valid & fm)[0]
            sel = idx[em.bh(pv[idx]) < 0.05] if len(idx) else np.array([], int)
            A_rows.append({"Candidates": run, "Filter": fname, "Method": tname, "Tested": len(idx),
                           "Selected": len(sel), "Sel_MHC-MHC": int((cls[sel] == "MHC-MHC").sum()),
                           "Sel_otherCis": int((cls[sel] == "other cis").sum()),
                           "Sel_trans": int((cls[sel] == "trans").sum()),
                           "MinP": float(pv[idx].min()) if len(idx) else np.nan})
        for mname, ranking in rk.items():
            top = [k for k in ranking if fm[k]][:10]
            A_rows.append({"Candidates": run, "Filter": fname, "Method": mname + " top10",
                           "Sel_MHC-MHC": int((cls[top] == "MHC-MHC").sum()),
                           "Sel_otherCis": int((cls[top] == "other cis").sum()),
                           "Sel_trans": int((cls[top] == "trans").sum())})
    runs[run] = (cand, Gc, ia, ib, tot, pos, valid, cls, p4, masks)
    log("A. %s candidates done (MHC in candidates: %d)" % (run, mhc[cand].sum()))
A = pd.DataFrame(A_rows)
A.to_csv(os.path.join(OUT, "A_filter_by_method.csv"), index=False)

# ------------------------------------------------------------------ B. conditioning test
cand, Gc, ia, ib, tot, pos, valid, cls, p4, _ = runs["plain"]
mm = np.where(valid & (cls == "MHC-MHC"))[0]
sig_set = set(SIG)
mm_nosig = np.array([k for k in mm if cand[ia[k]] not in sig_set and cand[ib[k]] not in sig_set], int)
log("B. MHC-MHC testable pairs: %d (%d without a signal SNP)" % (len(mm), len(mm_nosig)))
covsig = np.column_stack([PCS] + [X[:, j] for j in SIG])
B_rows = {}
for lab, cov, idx in (("cells_noCov", None, mm_nosig), ("indiv_noCov", None, mm_nosig),
                      ("indiv_PCs", PCS, mm_nosig), ("indiv_PCs+MHCsignals", covsig, mm_nosig)):
    if lab == "cells_noCov":
        pv = p4[idx]
    else:
        pv = iv.pair_lrt_individual(Gc, ia[idx], ib[idx], y, cov, "4df")
    B_rows[lab] = pv
Bdf = pd.DataFrame({"SNP_A": names[cand[ia[mm_nosig]]], "SNP_B": names[cand[ib[mm_nosig]]],
                    "Gene_A": GENES[cand[ia[mm_nosig]]], "Gene_B": GENES[cand[ib[mm_nosig]]]})
for lab, pv in B_rows.items():
    Bdf["p_" + lab] = pv
    Bdf["q_" + lab] = em.bh(pv)
Bdf = Bdf.sort_values("p_cells_noCov")
Bdf.to_csv(os.path.join(OUT, "B_mhc_pairs_conditioning.csv"), index=False)
Bsum = pd.DataFrame([{"Model": lab, "Pairs": len(pv), "p<0.05": int((pv < 0.05).sum()),
                      "BH_q<0.05": int((em.bh(pv) < 0.05).sum()), "p==1 (no fit)": int((pv >= 1 - 1e-12).sum()),
                      "MinP": float(pv.min()),
                      "Median_p": float(np.median(pv))} for lab, pv in B_rows.items()])
Bsum.to_csv(os.path.join(OUT, "B_conditioning_summary.csv"), index=False)
print("\nB. MHC-MHC interactions before and after conditioning:\n", Bsum.to_string(index=False))

# ------------------------------------------------------------------ C. ERAP1 x MHC signals
erap = np.array([j for j, g in enumerate(GENES) if "ERAP1" in str(g).split(";")], int)
C_rows = []
for k, s in enumerate(SIG):
    others = [j for j in SIG if j != s]
    cov = np.column_stack([PCS] + [X[:, j] for j in others]) if others else PCS
    G2 = np.column_stack([X[:, s], X[:, erap]])
    iaa = np.zeros(len(erap), int); ibb = np.arange(1, len(erap) + 1)
    p1 = iv.pair_lrt_individual(G2, iaa, ibb, y, cov, "1df")
    p4_ = iv.pair_lrt_individual(G2, iaa, ibb, y, cov, "4df")
    for e, a, b in zip(erap, p1, p4_):
        C_rows.append({"MHC_signal": names[s], "Signal_step": k + 1, "ERAP1_SNP": names[e],
                       "p_1df": a, "p_4df": b})
C = pd.DataFrame(C_rows)
if len(C):
    C["q_1df"] = em.bh(C.p_1df.values)
C.to_csv(os.path.join(OUT, "C_erap1_x_mhc.csv"), index=False)
print("\nC. ERAP1 x MHC signals: %d tests, min p (1-df) %s" % (len(C), "%.3g" % C.p_1df.min() if len(C) else "NA"))

# ------------------------------------------------------------------ D. covariate-adjusted trans scan
cand, Gc, ia, ib, tot, pos, valid, cls, p4, masks = runs["capped"]
t = np.where(valid & masks["ldgraph"])[0]
p7 = iv.pair_lrt_individual(Gc, ia[t], ib[t], y, covsig, "4df")
p7b = iv.pair_lrt_individual(Gc, ia[t], ib[t], y, covsig, "1df")
D = pd.DataFrame({"SNP_A": names[cand[ia[t]]], "SNP_B": names[cand[ib[t]]], "Class": cls[t],
                  "p_cells_4df": p4[t], "p_M7_4df": p7, "q_M7_4df": em.bh(p7), "p_M7b_1df": p7b,
                  "q_M7b_1df": em.bh(p7b)}).sort_values("p_M7_4df")
D.to_csv(os.path.join(OUT, "D_covariate_adjusted_scan.csv"), index=False)
print("\nD. Covariate-adjusted scan: %d pairs | min q (4df) %.3g | min q (1df) %.3g"
      % (len(t), D.q_M7_4df.min(), D.q_M7b_1df.min()))
Dt = D.head(10).copy()
for c_ in ("SNP_A", "SNP_B"):
    j_ = [list(names).index(s_) for s_ in Dt[c_]]
    Dt[c_.replace("SNP", "CHR")] = CHR[j_]; Dt[c_.replace("SNP", "MAF")] = np.round(np.minimum(X[:, j_].mean(0) / 2, 1 - X[:, j_].mean(0) / 2), 3)
    Dt[c_.replace("SNP", "Gene")] = GENES[j_]
print(Dt.to_string(index=False))
print("\n3x3 tables (cases / controls) of the five top pairs of the covariate-adjusted scan:")
for _, r_ in D.head(5).iterrows():
    a_, b_ = name_to_idx[r_.SNP_A], name_to_idx[r_.SNP_B]
    tab = pd.crosstab(X[:, a_].astype(int), X[:, b_].astype(int), values=y, aggfunc="sum",
                      rownames=[r_.SNP_A], colnames=[r_.SNP_B]).fillna(0).astype(int)
    tot_ = pd.crosstab(X[:, a_].astype(int), X[:, b_].astype(int), rownames=[r_.SNP_A], colnames=[r_.SNP_B])
    print("\n%s (rows) x %s (columns); q_M7 = %.3g" % (r_.SNP_A, r_.SNP_B, r_.q_M7_4df))
    print((tab.astype(str) + " / " + (tot_ - tab).astype(str)).to_string())

# ------------------------------------------------------------------ E. zero-missingness sensitivity
raw = pd.read_csv(DATA)
raw = raw[list(names)]
nomiss = raw.isna().sum(0).values == 0


def lam_nonmhc(cols):
    Dm = np.column_stack([np.ones(n), PCS])
    _, mu, _ = iv.fit_logit(Dm, y)
    w = mu * (1 - mu); Xs = X[:, cols].astype(float)
    WD = Dm * w[:, None]; M = np.linalg.pinv(Dm.T @ WD); Aa = Xs.T @ WD
    V = (Xs ** 2 * w[:, None]).sum(0) - np.einsum("pc,cd,pd->p", Aa, M, Aa)
    chi = (Xs.T @ (y - mu)) ** 2 / np.maximum(V, 1e-8)
    return float(np.median(chi) / stats.chi2.ppf(0.5, 1))


def liability_r2(cols):
    oof = np.zeros(n)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", C=0.05, solver="liblinear",
                                                               max_iter=3000))
        m.fit(X[a][:, cols], y[a])
        oof[b] = m.decision_function(X[b][:, cols])
    r2o = np.corrcoef(oof, y)[0, 1] ** 2
    K, P = PREV, y.mean()
    t_ = stats.norm.isf(K); z = stats.norm.pdf(t_)
    C_ = K * (1 - K) / z ** 2 * K * (1 - K) / (P * (1 - P))
    theta = z / K * (P - K) / (1 - K) * (z / K * (P - K) / (1 - K) - t_)
    return r2o, r2o * C_ / (1 + r2o * theta * C_)


E_rows = []
for lab, keep in (("all SNPs", np.ones(p, bool)), ("zero missing in both groups", nomiss)):
    nm = np.where(keep & ~mhc)[0]; mh = np.where(keep & mhc)[0]
    r2o, r2l = liability_r2(mh)
    E_rows.append({"SNP set": lab, "SNPs": int(keep.sum()), "MHC SNPs": len(mh),
                   "lambda_nonMHC": lam_nonmhc(nm), "MHC_R2_observed": r2o, "MHC_R2_liability": r2l})
E = pd.DataFrame(E_rows)
E.to_csv(os.path.join(OUT, "E_missingness_sensitivity.csv"), index=False)
print("\nE. Zero-missingness sensitivity:\n", E.round(4).to_string(index=False))
print("\nA. Filter x method (AS data):\n", A.to_string(index=False))
log("done; outputs in", OUT)
