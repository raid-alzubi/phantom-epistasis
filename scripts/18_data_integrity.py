# ================================================================
# 18_data_integrity.py : data-integrity checks requested in review
#
#   A. Differential missingness per SNP: Fisher's exact test (cases vs controls),
#      compared with the two-proportion z-test used in QC
#   B. Sample-level call rates by group (distribution, Mann-Whitney test,
#      concentration of missing calls in few samples)
#   C. X-chromosome coding: genotype-code counts, heterozygous calls per sample,
#      MAF of X SNPs (explains why sex could not be inferred)
#   D. Interaction results with missing calls treated as missing (pairwise
#      deletion) instead of median imputation: plain and region-capped candidates,
#      4-df and 1-df tests, with and without the LD-graph exclusion
#
# Inputs: AS_RAW  = CSV before QC (all SNPs incl. X, missing calls as empty/NaN)
#         AS_DATA = analysis CSV after QC (missing calls still present)
#         AS_ANN  = snp_annotation.csv
# Outputs (outputs/data_integrity/): snp_missingness_fisher.csv, sample_callrates.csv,
#         x_chromosome.csv, missing_sensitivity_pairs.csv, integrity_summary.txt
#
#   !python scripts/18_data_integrity.py 2>&1 | tee logs/18_data_integrity.log
# ================================================================
import os, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import chi2

from phantomepi import epi_methods as em
from phantomepi import indiv as iv

warnings.filterwarnings("ignore")
RAW = os.environ.get("AS_RAW", "data/snp_dataset_qc_clean.csv")
DATA = os.environ.get("AS_DATA", "data/snp_dataset_autosomal_clean.csv")
ANN = os.environ.get("AS_ANN", "data/snp_annotation.csv")
OUT = os.environ.get("INTEG_OUT", "outputs/data_integrity")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LINES = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)
    LINES.append(s)


def read_raw(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c in iv.NON_SNP_COLUMNS])
    y = pd.to_numeric(df.pop("y")).values.astype(int)
    G = df.apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    return G, y, np.array(df.columns)


# ------------------------------------------------------------------ A + B + C on the raw file
if os.path.exists(RAW):
    G, y, names = read_raw(RAW)
    log("RAW file: %d samples (%d cases), %d SNPs" % (len(y), y.sum(), G.shape[1]))
    M = np.isnan(G)
    case, ctrl = y == 1, y == 0
    mc, mk = M[case].sum(0), M[ctrl].sum(0)
    nc, nk = case.sum(), ctrl.sum()
    # A. Fisher's exact test per SNP
    pf = np.ones(G.shape[1])
    for j in np.where((mc + mk) > 0)[0]:
        pf[j] = stats.fisher_exact([[mc[j], nc - mc[j]], [mk[j], nk - mk[j]]])[1]
    p1, p2 = mc / nc, mk / nk
    pp = (mc + mk) / (nc + nk)
    se = np.sqrt(pp * (1 - pp) * (1 / nc + 1 / nk))
    pz = np.where(se > 0, 2 * stats.norm.sf(np.abs(p1 - p2) / np.where(se > 0, se, 1)), 1.0)
    A = pd.DataFrame({"SNP": names, "miss_cases": mc, "miss_controls": mk, "p_fisher": pf, "p_ztest": pz})
    A.to_csv(os.path.join(OUT, "snp_missingness_fisher.csv"), index=False)
    m_any = int(((mc + mk) > 0).sum())
    log("A. SNPs with any missing call: %d (cases %d, controls %d)" % (m_any, (mc > 0).sum(), (mk > 0).sum()))
    log("   Fisher p<1e-5: %d | Fisher Bonferroni (0.05/%d): %d | z-test p<1e-5: %d"
        % ((pf < 1e-5).sum(), len(pf), (pf < 0.05 / len(pf)).sum(), (pz < 1e-5).sum()))
    log("   Fisher p<0.05: %d ; largest case-missing count: %d of %d" % ((pf < 0.05).sum(), mc.max(), nc))
    log("   Missing calls in cases %d, in controls %d (ratio %.1f)" % (mc.sum(), mk.sum(), mc.sum() / max(mk.sum(), 1)))
    # B. Sample call rates
    smiss = M.mean(1)
    B = pd.DataFrame({"y": y, "missing_rate": smiss, "n_missing": M.sum(1)})
    B.to_csv(os.path.join(OUT, "sample_callrates.csv"), index=False)
    for lab, msk in (("cases", case), ("controls", ctrl)):
        s = smiss[msk]
        log("B. %s: samples with any missing %d of %d; missing rate mean %.5f, median %.5f, 95th pct %.5f, max %.5f"
            % (lab, (s > 0).sum(), msk.sum(), s.mean(), np.median(s), np.percentile(s, 95), s.max()))
    log("   Mann-Whitney cases vs controls: p = %.3g" % stats.mannwhitneyu(smiss[case], smiss[ctrl]).pvalue)
    tot_m = M[case].sum()
    if tot_m > 0:
        srt = np.sort(M[case].sum(1))[::-1]
        log("   Share of case missing calls in the 5%% / 10%% of cases with most missing: %.2f / %.2f"
            % (srt[:max(1, int(0.05 * nc))].sum() / tot_m, srt[:max(1, int(0.10 * nc))].sum() / tot_m))
    # C. X chromosome
    ann = pd.read_csv(ANN, dtype={"CHR": str}).drop_duplicates("SNP").set_index("SNP").reindex(names)
    chrom = ann["CHR"].fillna("NA").astype(str).str.replace("chr", "", regex=False).values
    xm = np.isin(chrom, ["X", "23"])
    if xm.any():
        Xg = G[:, xm]
        codes = {k: int(np.nansum(Xg == k)) for k in (0, 1, 2)}
        het = np.nansum(Xg == 1, axis=1)
        nonmiss = (~np.isnan(Xg)).sum(1)
        af = np.nanmean(Xg, 0) / 2
        maf = np.minimum(af, 1 - af)
        Cx = pd.DataFrame({"SNP": names[xm], "MAF": maf, "het_calls": np.nansum(Xg == 1, axis=0),
                           "code0": np.nansum(Xg == 0, axis=0), "code2": np.nansum(Xg == 2, axis=0)})
        Cx.to_csv(os.path.join(OUT, "x_chromosome.csv"), index=False)
        log("C. X SNPs: %d | genotype codes 0/1/2: %d / %d / %d" % (xm.sum(), codes[0], codes[1], codes[2]))
        log("   samples with no heterozygous X call: cases %.3f, controls %.3f"
            % ((het[case] == 0).mean(), (het[ctrl] == 0).mean()))
        log("   X SNPs with MAF < 0.01: %d of %d; median MAF %.4f; SNPs with any het call: %d"
            % ((maf < 0.01).sum(), xm.sum(), np.nanmedian(maf), (Cx.het_calls > 0).sum()))
        log("   heterozygous X calls per sample: median %.1f, 95th pct %.1f (of median %d genotyped X SNPs)"
            % (np.median(het), np.percentile(het, 95), np.median(nonmiss)))
    else:
        log("C. no X-chromosome SNPs found in the raw file")
else:
    log("RAW file %s not found: parts A-C skipped" % RAW)

# ------------------------------------------------------------------ D. pairwise deletion vs median imputation
X, yy, nm = iv.load_genotypes(DATA)
Graw, y2, nm2 = read_raw(DATA)
col = {s: k for k, s in enumerate(nm2)}
Rm = Graw[:, [col[s] for s in nm]]          # same SNP set as the analysis, NaN where missing
CHR, POS = iv.load_annotation(ANN, nm)
groups = em.ld_groups(X, 0.05)
s_, _ = chi2(X, yy)
order = np.argsort(np.nan_to_num(s_))[::-1]
log("D. analysis data: %d samples, %d SNPs, %d with any missing call" % (len(yy), X.shape[1], np.isnan(Rm).any(0).sum()))


def tables_pairwise(Gnan, y):
    """3x3 case/total tables using only samples observed at both SNPs (missing -> code 3, dropped)."""
    n, k = Gnan.shape
    Gi = np.where(np.isnan(Gnan), 3, np.rint(Gnan)).astype(int)
    keep9 = np.array([a * 4 + b for a in range(3) for b in range(3)])
    tots, poss = [], []
    for a in range(k - 1):
        m = k - a - 1
        c = (Gi[:, a][:, None] * 4 + Gi[:, a + 1:] + 16 * np.arange(m)[None, :]).ravel()
        w = np.broadcast_to(y[:, None].astype(float), (n, m)).ravel()
        t16 = np.bincount(c, minlength=16 * m).reshape(m, 16)
        p16 = np.bincount(c, weights=w, minlength=16 * m).reshape(m, 16)
        tots.append(t16[:, keep9]); poss.append(p16[:, keep9])
    return np.vstack(tots).astype(float), np.vstack(poss)


rows, summ = [], []
for run, cap in (("plain", 0), ("capped", 20)):
    cand = em.select_candidates(order, groups, 200, cap)
    Gc = X[:, cand]
    ia, ib, tot, pos, valid = em.prepare_pairs(Gc, yy)
    tot2, pos2 = tables_pairwise(Rm[:, cand], yy)
    r2 = np.nan_to_num(np.corrcoef(Gc.T) ** 2)[ia, ib]
    valid2 = (tot2 >= em.MIN_CELL).all(1) & (r2 < em.LD_R2_MAX)
    same = groups[cand[ia]] == groups[cand[ib]]
    for test, fn in (("4df", em.lrt_4df), ("1df", em.lrt_1df)):
        p_imp, p_del = np.ones(len(ia)), np.ones(len(ia))
        v = np.where(valid)[0]; p_imp[v] = fn(tot[v], pos[v])
        v2 = np.where(valid2)[0]; p_del[v2] = fn(tot2[v2], pos2[v2])
        for rule, ex in (("none", np.zeros(len(ia), bool)), ("ldgraph", same)):
            s1 = set(np.where(valid & ~ex)[0][em.bh(p_imp[valid & ~ex]) < 0.05]) if (valid & ~ex).any() else set()
            s2 = set(np.where(valid2 & ~ex)[0][em.bh(p_del[valid2 & ~ex]) < 0.05]) if (valid2 & ~ex).any() else set()
            both = valid & valid2 & ~ex
            rho = stats.spearmanr(-np.log10(p_imp[both] + 1e-300), -np.log10(p_del[both] + 1e-300)).correlation if both.sum() > 2 else np.nan
            mhc = iv.mhc_mask(CHR, POS)
            summ.append({"Candidates": run, "Test": test, "Exclusion": rule,
                         "Testable_imputed": int((valid & ~ex).sum()), "Testable_deleted": int((valid2 & ~ex).sum()),
                         "Selected_imputed": len(s1), "Selected_deleted": len(s2), "Selected_both": len(s1 & s2),
                         "Selected_trans_imputed": sum(CHR[cand[ia[k]]] != CHR[cand[ib[k]]] for k in s1),
                         "Selected_trans_deleted": sum(CHR[cand[ia[k]]] != CHR[cand[ib[k]]] for k in s2),
                         "Spearman_log10p": rho,
                         "Max_abs_diff_log10p": float(np.max(np.abs(np.log10(p_imp[both] + 1e-300) - np.log10(p_del[both] + 1e-300)))) if both.any() else np.nan})
            for k in sorted(s1 ^ s2):
                rows.append({"Candidates": run, "Test": test, "Exclusion": rule, "SNP_A": nm[cand[ia[k]]],
                             "SNP_B": nm[cand[ib[k]]], "p_imputed": p_imp[k], "p_deleted": p_del[k],
                             "selected_imputed": k in s1, "selected_deleted": k in s2,
                             "MHC_MHC": bool(mhc[cand[ia[k]]] and mhc[cand[ib[k]]])})
S = pd.DataFrame(summ)
S.to_csv(os.path.join(OUT, "missing_sensitivity_summary.csv"), index=False)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "missing_sensitivity_pairs.csv"), index=False)
pd.set_option("display.width", 250)
print("\nD. Median imputation vs pairwise deletion (BH q<0.05):\n", S.round(4).to_string(index=False))
LINES.append(S.round(4).to_string(index=False))
open(os.path.join(OUT, "integrity_summary.txt"), "w").write("\n".join(LINES) + "\n")
log("done; outputs in", OUT)
