# ================================================================
# 02_qc.py : genotype quality control used in the paper
#
#   1. Hardy-Weinberg equilibrium in controls: chi-square test, 1 df,
#      remove p < 1e-6
#   2. Differential missingness cases vs controls: two-proportion z-test,
#      remove p < 1e-5
#   3. Remove non-autosomal or unmapped SNPs (needs snp_annotation.csv)
#
# Input : CSV with one column per SNP (allele counts 0/1/2, missing
#         allowed) and the case-control label in column "y" (1 = case).
# Output: data/snp_dataset_autosomal_clean.csv + qc_outputs/qc_report.csv
#
# The analysis scripts additionally drop SNPs with MAF < 0.01 or
# missingness > 0.2 when they load the data.
#
#   python scripts/02_qc.py
# ================================================================
import os
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

DATA = os.environ.get("AS_DATA", "data/snp_dataset_qc_clean.csv")
ANN = os.environ.get("AS_ANN", "data/snp_annotation.csv")
OUT = os.environ.get("AS_CLEAN", "data/snp_dataset_autosomal_clean.csv")
REP = os.environ.get("QC_OUT", "qc_outputs")
HWE_P = float(os.environ.get("QC_HWE_P", "1e-6"))
MISS_P = float(os.environ.get("QC_MISS_P", "1e-5"))
os.makedirs(REP, exist_ok=True)


def hwe_chi2(n0, n1, n2):
    """Hardy-Weinberg chi-square test, 1 df (as described in the paper)."""
    n = n0 + n1 + n2
    if n == 0:
        return 1.0
    p = (2 * n0 + n1) / (2.0 * n)
    if p <= 0 or p >= 1:
        return 1.0
    e = np.array([p * p, 2 * p * (1 - p), (1 - p) ** 2]) * n
    o = np.array([n0, n1, n2], float)
    return float(chi2.sf(((o - e) ** 2 / e).sum(), 1))


def two_prop_z(k1, n1, k2, n2):
    """Two-proportion z-test (pooled), two-sided."""
    if n1 == 0 or n2 == 0:
        return 1.0
    p = (k1 + k2) / (n1 + n2)
    if p <= 0 or p >= 1:
        return 1.0
    z = (k1 / n1 - k2 / n2) / np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return float(2 * norm.sf(abs(z)))


df = pd.read_csv(DATA)
df = df.drop(columns=[c for c in ["Unnamed: 0"] if c in df.columns])
y = pd.to_numeric(df["y"]).values.astype(int)
snps = [c for c in df.columns if c != "y"]
G = df[snps].apply(pd.to_numeric, errors="coerce").values
print("Samples %d (cases %d, controls %d) | SNPs %d" % (len(y), (y == 1).sum(), (y == 0).sum(), len(snps)))

ctrl = G[y == 0]
rows = []
for j, s in enumerate(snps):
    g = ctrl[:, j]
    g = g[~np.isnan(g)]
    c0, c1, c2 = (g == 0).sum(), (g == 1).sum(), (g == 2).sum()
    p_hwe = hwe_chi2(c0, c1, c2)
    m = np.isnan(G[:, j])
    p_miss = two_prop_z(m[y == 1].sum(), (y == 1).sum(), m[y == 0].sum(), (y == 0).sum())
    rows.append({"SNP": s, "HWE_p_controls": p_hwe, "Miss_case": m[y == 1].mean(),
                 "Miss_ctrl": m[y == 0].mean(), "DiffMiss_p": p_miss})
R = pd.DataFrame(rows)
R["fail_HWE"] = R["HWE_p_controls"] < HWE_P
R["fail_DiffMiss"] = R["DiffMiss_p"] < MISS_P

if os.path.exists(ANN):
    ann = pd.read_csv(ANN, dtype={"CHR": str}).drop_duplicates("SNP").set_index("SNP")
    chr_ = ann["CHR"].reindex(R["SNP"]).astype(str).str.replace("chr", "", regex=False).values
    pos_ = pd.to_numeric(ann["POS"].reindex(R["SNP"]), errors="coerce").values
    R["CHR"] = chr_
    R["fail_nonautosomal"] = ~pd.Series(chr_).isin([str(i) for i in range(1, 23)]).values | np.isnan(pos_)
    R["is_X"] = pd.Series(chr_).eq("X").values
else:
    print("WARNING: %s not found; non-autosomal SNPs are NOT removed" % ANN)
    R["fail_nonautosomal"] = False
    R["is_X"] = False

R["removed"] = R["fail_HWE"] | R["fail_DiffMiss"] | R["fail_nonautosomal"]
R.to_csv(os.path.join(REP, "qc_report.csv"), index=False)
print("Fail HWE (controls, p<%.0e): %d" % (HWE_P, R["fail_HWE"].sum()))
print("Fail differential missingness (p<%.0e): %d" % (MISS_P, R["fail_DiffMiss"].sum()))
print("Non-autosomal or unmapped: %d (X: %d)" % (R["fail_nonautosomal"].sum(), R["is_X"].sum()))
keep = R.loc[~R["removed"], "SNP"].tolist()
print("SNPs kept: %d" % len(keep))
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
df[keep + ["y"]].to_csv(OUT, index=False)
print("Saved", OUT)
