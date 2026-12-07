# ================================================================
# 19_exact_tail.py : tail-accurate p-values for every false selection of script 15
#
# Script 15 re-tested each false selection with 1e5 parametric-bootstrap tables,
# which cannot resolve p-values below about 1e-5. Here the 3x3 tables are
# regenerated exactly (same seeds as script 15) and every selection whose bootstrap
# showed no exceedance is re-tested with TAIL_B2 tables (default 5e5; resolution
# about 2e-6, below the BH threshold of about 8e-6 for a single selection). Each selection is then compared with the Benjamini-Hochberg threshold
# it needed (0.05 * k / m, k = selections in that replicate, m = tested pairs), and
# the FWER is recomputed counting only selections that survive.
#
# Input : SCREEN_FALSE = outputs/null_screening/screen_false.csv (from script 15)
#         SCREEN_FWER  = outputs/null_screening/screen_fwer.csv  (for replicate counts)
# Output: outputs/exact_tail/exact_tail_pairs.csv, exact_tail_fwer.csv
#
#   !SCREEN_FALSE=.../screen_false.csv SCREEN_FWER=.../screen_fwer.csv \
#      python scripts/19_exact_tail.py 2>&1 | tee logs/19_exact_tail.log
# ================================================================
import os, time, warnings
JOBS = int(os.environ.get("TAIL_JOBS", str(os.cpu_count() or 1)))
if JOBS > 1:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
import multiprocessing as mp
import numpy as np
import pandas as pd

from phantomepi import epi_methods as em
from phantomepi import indiv as iv

warnings.filterwarnings("ignore")
DATA = os.environ.get("AS_DATA", "data/snp_dataset_autosomal_clean.csv")
ANN = os.environ.get("AS_ANN", "data/snp_annotation.csv")
FALSE = os.environ.get("SCREEN_FALSE", "outputs/null_screening/screen_false.csv")
FWER = os.environ.get("SCREEN_FWER", "outputs/null_screening/screen_fwer.csv")
OUT = os.environ.get("TAIL_OUT", "outputs/exact_tail")
B2 = int(os.environ.get("TAIL_B2", "500000"))
HIDS = [float(v) for v in os.environ.get("SCREEN_HID", "0").split(",")]
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


X, _, names = iv.load_genotypes(DATA)
CHR, POS = iv.load_annotation(ANN, names)
n, p = X.shape
mhc = iv.mhc_mask(CHR, POS)
maf = np.minimum(X.mean(0) / 2, 1 - X.mean(0) / 2)
hid_pool = np.where(mhc & (maf >= 0.05) & (maf <= 0.25))[0]
main_pool = np.where(~mhc & (maf >= 0.10) & (CHR != "NA"))[0]
idx = {s: k for k, s in enumerate(names)}
F = pd.read_csv(FALSE)
log("false selections: %d" % len(F))


def regenerate(hid, rep):
    """Phenotype and half-sample split exactly as in script 15 (RNG calls in the same order)."""
    hi = HIDS.index(hid)
    rng = np.random.RandomState(15000 + 10000 * hi + (rep - 1))
    h = rng.choice(hid_pool)
    mains = rng.choice(main_pool, 5, replace=False)
    eta = hid * (X[:, h] > 0) + 0.3 * X[:, mains].sum(1)
    eta = eta - np.median(eta)
    y = (rng.rand(n) < 1 / (1 + np.exp(-eta))).astype(int)
    half = rng.permutation(n)
    return y, np.sort(half[n // 2:])


def one(task):
    i, r = task
    y, B = regenerate(r.BetaHid, int(r.Rep))
    tst = np.arange(n) if r.Design in ("chi2", "random") else B
    a, b = idx[r.SNP_A], idx[r.SNP_B]
    Gc = X[np.ix_(tst, [a, b])]
    _, _, tot, pos, _ = em.prepare_pairs(Gc, y[tst])
    stat = "lrt4" if r.Test.startswith("4df") else "lrt1"
    p_asym = float((em.lrt_4df if stat == "lrt4" else em.lrt_1df)(tot, pos)[0])
    if int(r.exceedances) == 0:
        pt, ex, Bd = iv.tail_pvalue(tot[0], pos[0], stat, B2, np.random.default_rng(1000003 * i + 7))
    else:
        pt, ex, Bd = float(r.p_tail), int(r.exceedances), int(r.B)
    return i, p_asym, pt, ex, Bd


tasks = list(F.iterrows())
res = []
if JOBS > 1:
    with mp.get_context("fork").Pool(JOBS) as pool:
        for k, out in enumerate(pool.imap_unordered(one, tasks, chunksize=2)):
            res.append(out)
            if (k + 1) % 25 == 0:
                log("%d / %d" % (k + 1, len(tasks)))
else:
    for k, t_ in enumerate(tasks):
        res.append(one(t_))
        if (k + 1) % 25 == 0:
            log("%d / %d" % (k + 1, len(tasks)))
R = pd.DataFrame(res, columns=["i", "p_asym_regen", "p_exact", "exceed_exact", "B_exact"]).set_index("i").sort_index()
F = F.join(R)
dev = np.abs(np.log10(F.p_asym_regen) - np.log10(F.p_asymptotic))
log("regeneration check: max |log10 p difference| vs script 15 = %.2e (should be ~0)" % dev.max())
F["k_in_rep"] = F.groupby(["BetaHid", "Rep", "Design", "Test"]).SNP_A.transform("size")
F["bh_threshold"] = 0.05 * F.k_in_rep / F.Tested
F["survives"] = F.p_exact <= F.bh_threshold
F.to_csv(os.path.join(OUT, "exact_tail_pairs.csv"), index=False)

reps = pd.read_csv(FWER).groupby(["BetaHid", "Design"]).Reps.max() if os.path.exists(FWER) else None
S = []
for (hid, des, test), g in F.groupby(["BetaHid", "Design", "Test"]):
    m = int(reps.loc[(hid, des)]) if reps is not None else 1000
    k0 = g.groupby("Rep").size().shape[0]
    k1 = g[g.survives].groupby("Rep").size().shape[0]
    lo, hi = iv.clopper_pearson(k1, m)
    S.append({"BetaHid": hid, "Design": des, "Test": test, "Reps": m, "Selections": len(g),
              "Selections_surviving": int(g.survives.sum()), "FWER_asymptotic": k0 / m,
              "FWER_exact": k1 / m, "FWER_exact_lo": lo, "FWER_exact_hi": hi,
              "Median_ratio_exact_to_asym": float(np.median(g.p_exact / g.p_asymptotic))})
S = pd.DataFrame(S)
S.to_csv(os.path.join(OUT, "exact_tail_fwer.csv"), index=False)
pd.set_option("display.width", 220)
print("\nFWER with asymptotic p-values vs tail-accurate p-values (nominal 0.05):\n", S.round(4).to_string(index=False))
log("done; outputs in", OUT)
