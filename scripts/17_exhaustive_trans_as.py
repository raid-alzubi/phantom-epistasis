# ================================================================
# 17_exhaustive_trans_as.py : screening-free scan of all inter-chromosomal pairs (AS data)
#
# Runs PLINK 1.9 --fast-epistasis boost on ALL QC'd SNPs (no candidate screening),
# keeps pairs on different chromosomes, and applies Benjamini-Hochberg and
# Bonferroni over the number of inter-chromosomal pairs. Same-chromosome pairs are
# also reported separately, to show what an unrestricted exhaustive scan finds.
#
# Outputs (outputs/exhaustive_as/): exhaustive_trans_top.csv, exhaustive_summary.csv
#   !PLINK=./plink python scripts/17_exhaustive_trans_as.py 2>&1 | tee logs/17_exhaustive_as.log
# Use AS_DATA=... to run it on the file with all controls.
# ================================================================
import os, time, tempfile
import numpy as np
import pandas as pd

from phantomepi import epi_methods as em
from phantomepi import indiv as iv
from phantomepi import plinkio as pk

DATA = os.environ.get("AS_DATA", "data/snp_dataset_autosomal_clean.csv")
ANN = os.environ.get("AS_ANN", "data/snp_annotation.csv")
OUT = os.environ.get("EXH_OUT", "outputs/exhaustive_as")
PLINK = os.environ.get("PLINK", "plink")
THREADS = int(os.environ.get("EXH_THREADS", str(os.cpu_count() or 1)))
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


X, y, names = iv.load_genotypes(DATA)
CHR, POS = iv.load_annotation(ANN, names)
ann = pd.read_csv(ANN, dtype={"CHR": str}).drop_duplicates("SNP").set_index("SNP").reindex(names)
GENES = ann["GENES"].fillna("").astype(str).values
mhc = iv.mhc_mask(CHR, POS)
idx = {s: k for k, s in enumerate(names)}
prefix = os.path.join(tempfile.mkdtemp(prefix="exh_as_"), "as_all")   # local disk
pk.write_bed(X, prefix, names, CHR, POS, y)
log("samples %d (%d cases) | SNPs %d | PLINK threads %d" % (len(y), y.sum(), len(names), THREADS))

E = pk.run_epistasis(PLINK, prefix, prefix + "_boost", "boost", epi1=1e-4, threads=THREADS)
log("PLINK reported %d pairs with p <= 1e-4" % len(E))
a = np.array([idx.get(s, -1) for s in E["SNP1"]]); b = np.array([idx.get(s, -1) for s in E["SNP2"]])
ok = (a >= 0) & (b >= 0)
E, a, b = E[ok].reset_index(drop=True), a[ok], b[ok]
pv = E["P"].astype(float).values
known = (CHR[a] != "NA") & (CHR[b] != "NA")
trans = known & (CHR[a] != CHR[b])
m_trans = pk.n_trans_pairs(CHR)
nk = (CHR != "NA").sum()
m_all = int(nk * (nk - 1) / 2)


def bh_count(p_, m_):
    if len(p_) == 0:
        return 0
    s = np.sort(p_)
    ok_ = s <= 0.05 * np.arange(1, len(s) + 1) / m_
    return int(np.max(np.where(ok_)[0]) + 1) if ok_.any() else 0


rows = []
for lab, mask, m_ in (("inter-chromosomal only", trans, m_trans), ("all pairs (no exclusion)", known, m_all)):
    p_ = pv[mask]
    k_bh = bh_count(p_, m_)
    sel = np.where(mask)[0][np.argsort(p_)][:k_bh]
    rows.append({"Scan": lab, "PairsTested": m_, "BonferroniThreshold": 0.05 / m_,
                 "Selected_BH": k_bh, "Selected_Bonferroni": int((p_ <= 0.05 / m_).sum()),
                 "Selected_MHC-MHC": int((mhc[a[sel]] & mhc[b[sel]]).sum()),
                 "MinP": float(p_.min()) if len(p_) else np.nan})
S = pd.DataFrame(rows)
S.to_csv(os.path.join(OUT, "exhaustive_summary.csv"), index=False)
o = np.where(trans)[0][np.argsort(pv[trans])][:30]
T = pd.DataFrame({"SNP_A": names[a[o]], "CHR_A": CHR[a[o]], "Gene_A": GENES[a[o]], "MHC_A": mhc[a[o]],
                  "SNP_B": names[b[o]], "CHR_B": CHR[b[o]], "Gene_B": GENES[b[o]], "MHC_B": mhc[b[o]],
                  "P_boost": pv[o], "Bonferroni_P": np.minimum(pv[o] * m_trans, 1)})
T.to_csv(os.path.join(OUT, "exhaustive_trans_top.csv"), index=False)
pd.set_option("display.width", 220)
print("\n", S.to_string(index=False))
print("\nTop inter-chromosomal pairs:\n", T.head(15).to_string(index=False))
log("done; outputs in", OUT)
