# ================================================================
# 15_null_screening.py : why is the 4-df test slightly anti-conservative?
#
# Null replicates on the real genotypes (no epistasis; beta_hid = 0 by default),
# with four candidate designs:
#   chi2     top-200 by chi2 on all samples, tested on all samples (as in 12)
#   random   200 SNPs drawn at random (same region cap), tested on all samples
#   split    screened (chi2) on a random half, tested on the OTHER half
#   half     screened and tested on the same half (controls for the smaller n)
# If screening dependence explains the excess, 'random' and 'split' should be
# near 0.05 while 'chi2' and 'half' stay above it.
#
# Tail-accurate check: every pair selected by the LD-filtered 4-df / 1-df tests
# is re-tested with a parametric bootstrap under the main-effects model with
# NULL_TAIL_B draws (default 1e5), vectorised; p resolution about 1e-5.
#
# Outputs (outputs/null_screening/):
#   screen_reps.csv     one row per replicate x design x test variant
#   screen_fwer.csv     FWER with Clopper-Pearson 95% CI
#   screen_false.csv    every false selection with asymptotic and tail-accurate p
#
#   !SCREEN_REPS=1000 python scripts/15_null_screening.py 2>&1 | tee logs/15_null_screening.log
# ================================================================
import os, time, warnings
JOBS = int(os.environ.get("SCREEN_JOBS", str(os.cpu_count() or 1)))
if JOBS > 1:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_selection import chi2

from phantomepi import epi_methods as em
from phantomepi import indiv as iv

warnings.filterwarnings("ignore")
DATA = os.environ.get("AS_DATA", "data/snp_dataset_autosomal_clean.csv")
ANN = os.environ.get("AS_ANN", "data/snp_annotation.csv")
OUT = os.environ.get("SCREEN_OUT", "outputs/null_screening")
REPS = int(os.environ.get("SCREEN_REPS", "1000"))
HIDS = [float(v) for v in os.environ.get("SCREEN_HID", "0").split(",")]
DESIGNS = os.environ.get("SCREEN_DESIGNS", "chi2,random,split,half").split(",")
TAIL_B = int(os.environ.get("NULL_TAIL_B", "100000"))
N_CAND, CAP, LD_R2 = 200, 20, 0.05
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
mhc_idx = np.where(mhc)[0]
Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
er, ec = [], []
for s in range(0, p, 1000):
    cc = (Z[:, s:s + 1000].T @ Z) / n
    i, j = np.where(cc * cc > LD_R2)
    m = i + s < j
    er.append(i[m] + s); ec.append(j[m])
er, ec = np.concatenate(er), np.concatenate(ec)
log("samples %d | SNPs %d | designs %s | beta_hid %s" % (n, p, DESIGNS, HIDS))


def components(removed):
    keep = np.ones(p, bool); keep[list(removed)] = False
    m = keep[er] & keep[ec]
    return connected_components(coo_matrix((np.ones(m.sum()), (er[m], ec[m])), shape=(p, p)),
                                directed=False)[1]


def bh_sel(pv, mask):
    idx = np.where(mask)[0]
    return idx[em.bh(pv[idx]) < 0.05] if len(idx) else np.array([], int)


def run_rep(task):
    hi, hid, rep = task
    rows, false_rows = [], []
    rng = np.random.RandomState(15000 + 10000 * hi + rep)
    h = rng.choice(hid_pool)
    zh = Z[:, h]
    removed = set(mhc_idx[((Z[:, mhc].T @ zh) / n) ** 2 > 0.5]) | {h}
    mains = rng.choice(main_pool, 5, replace=False)
    eta = hid * (X[:, h] > 0) + 0.3 * X[:, mains].sum(1)
    eta = eta - np.median(eta)
    y = (rng.rand(n) < 1 / (1 + np.exp(-eta))).astype(int)
    groups = components(removed)
    kept = np.array([j for j in range(p) if j not in removed])
    half = rng.permutation(n)
    A, B = np.sort(half[: n // 2]), np.sort(half[n // 2:])

    for design in DESIGNS:
        if design == "chi2":
            scr, tst = np.arange(n), np.arange(n)
        elif design == "random":
            scr, tst = None, np.arange(n)
        elif design == "split":
            scr, tst = A, B
        else:                                   # half: screen and test on the same half
            scr, tst = B, B
        if scr is None:
            order = kept[rng.permutation(len(kept))]
        else:
            s_, _ = chi2(X[np.ix_(scr, kept)], y[scr])
            order = kept[np.argsort(np.nan_to_num(s_))[::-1]]
        cand = em.select_candidates(order, groups, N_CAND, CAP)
        Gc, yt = X[np.ix_(tst, cand)], y[tst]
        ia, ib, tot, pos, valid3 = em.prepare_pairs(Gc, yt)
        masks = iv.pair_filters(cand, ia, ib, CHR, POS, groups)
        mincell = tot.min(1)
        v = np.where(valid3)[0]
        p4, p1 = np.ones(len(ia)), np.ones(len(ia))
        p4[v] = em.lrt_4df(tot[v], pos[v]); p1[v] = em.lrt_1df(tot[v], pos[v])
        variants = {}
        for fname in ("none", "ldgraph", "trans_only"):
            fm = masks[fname]
            variants["4df|%s|cell3" % fname] = (bh_sel(p4, valid3 & fm), p4)
            variants["1df|%s|cell3" % fname] = (bh_sel(p1, valid3 & fm), p1)
            variants["4df|%s|cell10" % fname] = (bh_sel(p4, valid3 & fm & (mincell >= 10)), p4)
            variants["1df|%s|cell10" % fname] = (bh_sel(p1, valid3 & fm & (mincell >= 10)), p1)
        for name, (sel, _) in variants.items():
            rows.append({"BetaHid": hid, "Rep": rep + 1, "Design": design, "Variant": name,
                         "Selected": len(sel), "AnyFalse": float(len(sel) > 0),
                         "Tested": int((valid3 & masks[name.split("|")[1]]).sum())})
        for name in ("4df|ldgraph|cell3", "1df|ldgraph|cell3"):
            sel, pv = variants[name]
            stat = "lrt4" if name.startswith("4df") else "lrt1"
            for k in sel:
                pt, ex, Bd = iv.tail_pvalue(tot[k], pos[k], stat, TAIL_B, np.random.default_rng(rep * 7919 + k))
                a_, b_ = cand[ia[k]], cand[ib[k]]
                false_rows.append({"BetaHid": hid, "Rep": rep + 1, "Design": design, "Test": name,
                                   "SNP_A": names[a_], "SNP_B": names[b_], "SameChr": CHR[a_] == CHR[b_],
                                   "MinCell": float(mincell[k]), "Tested": int((valid3 & masks["ldgraph"]).sum()),
                                   "p_asymptotic": float(pv[k]), "p_tail": pt, "exceedances": ex, "B": Bd})
    return rows, false_rows


tasks = [(hi, hid, rep) for hi, hid in enumerate(HIDS) for rep in range(REPS)]
rows, false_rows = [], []
log("running %d replicates on %d processes" % (len(tasks), JOBS))


def collect(res, k):
    rows.extend(res[0]); false_rows.extend(res[1])
    if (k + 1) % 50 == 0 or k + 1 == len(tasks):
        R = pd.DataFrame(rows)
        cur = R[R.Variant == "4df|ldgraph|cell3"].groupby("Design").AnyFalse.mean().round(3).to_dict()
        log("%d / %d | FWER so far (4df, LD graph, cell 3) %s" % (k + 1, len(tasks), cur))
        R.to_csv(os.path.join(OUT, "screen_reps.csv"), index=False)
        pd.DataFrame(false_rows).to_csv(os.path.join(OUT, "screen_false.csv"), index=False)


if JOBS > 1:
    with mp.get_context("fork").Pool(JOBS) as pool:
        for k, res in enumerate(pool.imap_unordered(run_rep, tasks, chunksize=4)):
            collect(res, k)
else:
    for k, t_ in enumerate(tasks):
        collect(run_rep(t_), k)

R = pd.DataFrame(rows)
F = []
for (hid, des, var), g in R.groupby(["BetaHid", "Design", "Variant"]):
    k, m = int(g.AnyFalse.sum()), len(g)
    lo, hi_ = iv.clopper_pearson(k, m)
    F.append({"BetaHid": hid, "Design": des, "Variant": var, "Reps": m, "FalseReps": k, "FWER": k / m,
              "CI_low": lo, "CI_high": hi_, "MeanSelected": g.Selected.mean(), "MeanTested": g.Tested.mean()})
F = pd.DataFrame(F)
F.to_csv(os.path.join(OUT, "screen_fwer.csv"), index=False)
pd.set_option("display.width", 220)
print("\nFWER by candidate design (nominal 0.05):\n",
      F.pivot_table(index=["BetaHid", "Variant"], columns="Design", values="FWER").round(3).to_string())
print("\n95% CI (4df and 1df, LD graph):\n",
      F[F.Variant.str.contains("ldgraph")].round(3).to_string(index=False))
if false_rows:
    FR = pd.DataFrame(false_rows)
    FR.to_csv(os.path.join(OUT, "screen_false.csv"), index=False)
    FR["tail_below_bonf"] = FR.p_tail <= 0.05 / FR.Tested
    print("\nFalse selections (LD-filtered): %d" % len(FR))
    print(FR.groupby(["Design", "Test"]).agg(n=("p_tail", "size"), median_p_asym=("p_asymptotic", "median"),
                                             median_p_tail=("p_tail", "median"),
                                             zero_exceed=("exceedances", lambda s: int((s == 0).sum())),
                                             tail_gt_1e3=("p_tail", lambda s: int((s > 1e-3).sum())),
                                             tail_below_bonf=("tail_below_bonf", "mean")).to_string())
    print("Interpretation: exceedances = 0 means p_tail < 1/B, consistent with an extreme asymptotic p.")
log("done; outputs in", OUT)
