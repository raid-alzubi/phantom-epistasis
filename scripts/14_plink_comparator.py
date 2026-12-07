# ================================================================
# 14_plink_comparator.py : published-tool comparators (reviewer concern 1)
#
# Exports the plain top-200 and region-capped candidate sets of the AS data to
# PLINK text format and runs PLINK 1.9:
#   --epistasis              (logistic regression, 1-df allelic interaction)
#   --fast-epistasis boost   (BOOST log-linear test)
# Every pair is reported (--epi1 1); BH is applied here and pairs are
# classified as MHC-MHC / other cis (<5 Mb) / trans, with and without the
# LD-graph, distance and trans-only exclusions.
#
# Requires the PLINK 1.9 binary. On Colab, download the Linux x86_64 build from
# https://www.cog-genomics.org/plink/1.9/ , unzip it, and pass its path:
#   !PLINK=./plink python scripts/14_plink_comparator.py 2>&1 | tee logs/14_plink.log
# ================================================================
import os, subprocess, time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import chi2

from phantomepi import epi_methods as em
from phantomepi import indiv as iv

DATA = os.environ.get("AS_DATA", "data/snp_dataset_autosomal_clean.csv")
ANN = os.environ.get("AS_ANN", "data/snp_annotation.csv")
OUT = os.environ.get("PLINK_OUT", "outputs/plink_comparator")
PLINK = os.environ.get("PLINK", "plink")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


X, y, names = iv.load_genotypes(DATA)
CHR, POS = iv.load_annotation(ANN, names)
mhc = iv.mhc_mask(CHR, POS)
groups = em.ld_groups(X, 0.05)
s_, _ = chi2(X, y)
order = np.argsort(np.nan_to_num(s_))[::-1]
code = np.array(["A A", "A B", "B B"])


def export(cand, prefix):
    G = X[:, cand].astype(int)
    with open(prefix + ".map", "w") as f:
        for j in cand:
            f.write("%s\t%s\t0\t%d\n" % (CHR[j], names[j], int(max(POS[j], 1))))
    with open(prefix + ".ped", "w") as f:
        for i in range(len(y)):
            f.write("F%d I%d 0 0 0 %d %s\n" % (i, i, 2 if y[i] == 1 else 1, " ".join(code[G[i]])))


def read_epi(path):
    df = pd.read_csv(path, sep=r"\s+")
    return df.rename(columns=str.upper)


rows, pairs_out, conc = [], [], []
for run, cap in (("plain", 0), ("capped", 20)):
    cand = em.select_candidates(order, groups, 200, cap)
    cand = np.array([j for j in cand if CHR[j] != "NA"])
    prefix = os.path.join(OUT, "cand_" + run)
    export(cand, prefix)
    idx_of = {names[j]: k for k, j in enumerate(cand)}
    for test, flags in (("plink_logistic_epistasis", ["--epistasis", "--epi1", "1"]),
                        ("plink_fast_epistasis_boost", ["--fast-epistasis", "boost", "--epi1", "1"])):
        res = prefix + "_" + test
        cmd = [PLINK, "--file", prefix, "--allow-no-sex", "--out", res] + flags
        r = subprocess.run(cmd, capture_output=True, text=True)
        f = res + ".epi.cc"
        if r.returncode != 0 or not os.path.exists(f):
            log("PLINK failed for %s %s:\n%s" % (run, test, r.stdout[-1500:] + r.stderr[-1500:]))
            continue
        E = read_epi(f)
        a = np.array([idx_of.get(s, -1) for s in E["SNP1"]]); b = np.array([idx_of.get(s, -1) for s in E["SNP2"]])
        ok = (a >= 0) & (b >= 0)
        E, a, b = E[ok].reset_index(drop=True), a[ok], b[ok]
        ia, ib = np.minimum(a, b), np.maximum(a, b)
        pval = E["P"].astype(float).values
        # concordance with our cell-level tests on the same pairs
        Gc = X[:, cand]
        oia, oib, otot, opos, ovalid = em.prepare_pairs(Gc, y)
        olook = {(u, w): k for k, (u, w) in enumerate(zip(oia, oib))}
        ok_ = np.array([olook[(u, w)] for u, w in zip(ia, ib)])
        ours = em.lrt_4df(otot[ok_], opos[ok_]) if test.endswith("boost") else em.lrt_1df(otot[ok_], opos[ok_])
        vv = ovalid[ok_] & np.isfinite(pval) & (pval > 0)
        rho = stats.spearmanr(-np.log10(pval[vv]), -np.log10(np.clip(ours[vv], 1e-300, 1))).correlation
        s_pl = set(np.where(vv)[0][em.bh(pval[vv]) < 0.05]); s_us = set(np.where(vv)[0][em.bh(ours[vv]) < 0.05])
        conc.append({"Candidates": run, "Tool": test, "Ours": "4-df (M2)" if test.endswith("boost") else "1-df (M3b)",
                     "PairsCompared": int(vv.sum()), "Spearman_log10p": rho,
                     "MedianAbsDiff_log10p": float(np.median(np.abs(np.log10(pval[vv]) - np.log10(np.clip(ours[vv], 1e-300, 1))))),
                     "Selected_PLINK": len(s_pl), "Selected_ours": len(s_us), "Selected_both": len(s_pl & s_us)})
        c, q = CHR[cand], POS[cand]
        mm = mhc[cand][ia] & mhc[cand][ib]
        cis = (c[ia] == c[ib]) & (np.abs(q[ia] - q[ib]) < 5e6)
        cls = np.where(mm, "MHC-MHC", np.where(cis, "other cis", "trans"))
        masks = iv.pair_filters(cand, ia, ib, CHR, POS, groups)
        for fname, fm in masks.items():
            k = np.where(fm & np.isfinite(pval))[0]
            sel = k[em.bh(pval[k]) < 0.05] if len(k) else np.array([], int)
            top = k[np.argsort(pval[k])][:10]
            rows.append({"Candidates": run, "Tool": test, "Filter": fname, "Tested": len(k), "Selected": len(sel),
                         "Sel_MHC-MHC": int((cls[sel] == "MHC-MHC").sum()), "Sel_otherCis": int((cls[sel] == "other cis").sum()),
                         "Sel_trans": int((cls[sel] == "trans").sum()), "Top10_MHC-MHC": int((cls[top] == "MHC-MHC").sum()),
                         "MinP": float(pval[k].min()) if len(k) else np.nan})
        log("%s %s: %d pairs" % (run, test, len(E)))

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "plink_filter_by_tool.csv"), index=False)
Cc = pd.DataFrame(conc)
Cc.to_csv(os.path.join(OUT, "plink_concordance.csv"), index=False)
print("Concordance with our implementation (testable pairs, all nine cells >= 3):")
print(Cc.round(4).to_string(index=False))
print("Note: PLINK --epistasis uses additive main effects; our 1-df test uses genotypic main effects.\n")
pd.set_option("display.width", 200)
print(R.to_string(index=False))
log("done; outputs in", OUT)
