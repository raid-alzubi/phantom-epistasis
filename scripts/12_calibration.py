# ================================================================
# 12_calibration.py : null calibration of the interaction tests (reviewer concern 5)
#
# Semi-synthetic NULL replicates on the real genotypes (no epistasis):
#   * an untyped MHC variant with effect beta_hid in {0, 1, 3} (+5 additive SNPs)
#   * candidates: top 200 by chi2, max 20 per LD region (regions recomputed
#     after removing the causal SNP and its proxies)
#   * tests: 4-df (M2/M3) and 1-df (M3b) cell-level LRTs under several filters
#     (none, LD graph, distance 1/5/10 Mb, trans-only) and minimum cell counts
#     (3, 5, 10); optionally the individual-level covariate-adjusted test (M7)
#     on the first NULL_M7_REPS replicates
#   * every false selection is characterised (same chromosome?, distance,
#     MHC membership, smallest cell, max r2 with the removed causal SNP) and
#     re-tested with a parametric bootstrap under the main-effects model
#   * asymptotic vs bootstrap p-values for a random sample of tested pairs (QQ)
#
# Outputs (outputs/calibration/):
#   null_reps.csv        one row per replicate x test variant (selected, any false)
#   null_fwer.csv        FWER with Clopper-Pearson 95% CI per variant and beta_hid
#   null_false_pairs.csv every false selection with its features and bootstrap p
#   null_qq_sample.csv   asymptotic and bootstrap p for sampled pairs (for QQ plots)
#   null_pvalues_M3.csv.gz  all LD-filtered 4-df p-values (for genome-wide QQ)
#
#   !NULL_REPS=1000 python scripts/12_calibration.py 2>&1 | tee logs/12_calibration.log
# ================================================================
import os, time, warnings
JOBS = int(os.environ.get("NULL_JOBS", str(os.cpu_count() or 1)))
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
OUT = os.environ.get("NULL_OUT", "outputs/calibration")
REPS = int(os.environ.get("NULL_REPS", "1000"))
HIDS = [float(v) for v in os.environ.get("NULL_HID", "0,1,3").split(",")]
M7_REPS = int(os.environ.get("NULL_M7_REPS", "100"))
B_BOOT = int(os.environ.get("NULL_BOOT", "2000"))
QQ_PER_REP = int(os.environ.get("NULL_QQ_PER_REP", "3"))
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
PCS = iv.principal_components(X, 10, ~mhc)
Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
er, ec = [], []
for s in range(0, p, 1000):
    cc = (Z[:, s:s + 1000].T @ Z) / n
    i, j = np.where(cc * cc > LD_R2)
    m = i + s < j
    er.append(i[m] + s); ec.append(j[m])
er, ec = np.concatenate(er), np.concatenate(ec)
log("samples %d | SNPs %d | MHC %d | edges %d" % (n, p, mhc.sum(), len(er)))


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
    rows, false_rows, qq_rows, allp = [], [], [], []
    rng = np.random.RandomState(12000 + 10000 * hi + rep)
    h = rng.choice(hid_pool)
    zh = (X[:, h] - X[:, h].mean()) / (X[:, h].std() + 1e-8)
    removed = set(mhc_idx[((Z[:, mhc].T @ zh) / n) ** 2 > 0.5]) | {h}
    mains = rng.choice(main_pool, 5, replace=False)
    eta = hid * (X[:, h] > 0) + 0.3 * X[:, mains].sum(1)
    eta = eta - np.median(eta)
    y = (rng.rand(n) < 1 / (1 + np.exp(-eta))).astype(int)

    groups = components(removed)
    kept = np.array([j for j in range(p) if j not in removed])
    s_, _ = chi2(X[:, kept], y)
    cand = em.select_candidates(kept[np.argsort(np.nan_to_num(s_))[::-1]], groups, N_CAND, CAP)
    Gc = X[:, cand]
    ia, ib, tot, pos, valid3 = em.prepare_pairs(Gc, y)
    masks = iv.pair_filters(cand, ia, ib, CHR, POS, groups)
    mincell = tot.min(1)
    v = np.where(valid3)[0]
    p4, p1 = np.ones(len(ia)), np.ones(len(ia))
    p4[v] = em.lrt_4df(tot[v], pos[v]); p1[v] = em.lrt_1df(tot[v], pos[v])
    allp.append(p4[valid3 & masks["ldgraph"]])

    variants = {}
    for fname, fm in masks.items():
        variants["4df|%s|cell3" % fname] = bh_sel(p4, valid3 & fm)
        variants["1df|%s|cell3" % fname] = bh_sel(p1, valid3 & fm)
    for c in (5, 10):
        variants["4df|ldgraph|cell%d" % c] = bh_sel(p4, valid3 & masks["ldgraph"] & (mincell >= c))
        variants["1df|ldgraph|cell%d" % c] = bh_sel(p1, valid3 & masks["ldgraph"] & (mincell >= c))
    if rep < M7_REPS:
        mk = [j for j in mhc_idx if j not in removed]
        sig = iv.stepwise_signals(X[:, mk], y, np.column_stack([np.ones(n), PCS]), 0.05 / len(mk), 10)
        cov = np.column_stack([PCS] + [X[:, mk[j]] for j, _ in sig]) if sig else PCS
        t7 = np.where(valid3 & masks["ldgraph"])[0]
        p7 = np.ones(len(ia)); p7[t7] = iv.pair_lrt_individual(Gc, ia[t7], ib[t7], y, cov, "4df")
        variants["M7_4df_cov|ldgraph|cell3"] = bh_sel(p7, valid3 & masks["ldgraph"])

    for name, sel in variants.items():
        rows.append({"BetaHid": hid, "Rep": rep + 1, "Variant": name, "Selected": len(sel),
                     "AnyFalse": float(len(sel) > 0)})
    # characterise false selections of the LD-filtered tests
    for name in ("4df|ldgraph|cell3", "1df|ldgraph|cell3"):
        sel = variants[name]
        if len(sel) == 0:
            continue
        pb = iv.bootstrap_pvalues(tot[sel], pos[sel], "lrt4", B_BOOT, np.random.default_rng(rep))
        for k, b in zip(sel, pb):
            a_, b_ = cand[ia[k]], cand[ib[k]]
            ra = float(np.corrcoef(X[:, a_], X[:, h])[0, 1] ** 2)
            rb = float(np.corrcoef(X[:, b_], X[:, h])[0, 1] ** 2)
            false_rows.append({"BetaHid": hid, "Rep": rep + 1, "Test": name, "SNP_A": names[a_], "SNP_B": names[b_],
                               "CHR_A": CHR[a_], "CHR_B": CHR[b_], "SameChr": CHR[a_] == CHR[b_],
                               "DistMb": abs(POS[a_] - POS[b_]) / 1e6 if CHR[a_] == CHR[b_] else np.nan,
                               "MHC_A": bool(mhc[a_]), "MHC_B": bool(mhc[b_]), "MinCell": float(mincell[k]),
                               "MaxR2WithCausal": max(ra, rb), "p_asymptotic_4df": float(p4[k]),
                               "p_asymptotic_1df": float(p1[k]), "p_bootstrap_4df": float(b)})
    # QQ sample: asymptotic vs bootstrap for random LD-filtered testable pairs
    pool = np.where(valid3 & masks["ldgraph"])[0]
    if len(pool) and QQ_PER_REP > 0:
        pick = rng.choice(pool, min(QQ_PER_REP, len(pool)), replace=False)
        pb = iv.bootstrap_pvalues(tot[pick], pos[pick], "lrt4", 500, np.random.default_rng(10 ** 6 + rep))
        for k, b in zip(pick, pb):
            qq_rows.append({"BetaHid": hid, "Rep": rep + 1, "MinCell": float(mincell[k]),
                            "p_asymptotic": float(p4[k]), "p_bootstrap": float(b)})
    return rows, false_rows, qq_rows, allp


tasks = [(hi, hid, rep) for hi, hid in enumerate(HIDS) for rep in range(REPS)]
rows, false_rows, qq_rows, allp = [], [], [], []
log("running %d null replicates on %d processes" % (len(tasks), JOBS))


def collect(res, k):
    r_, f_, q_, a_ = res
    rows.extend(r_); false_rows.extend(f_); qq_rows.extend(q_); allp.extend(a_)
    if (k + 1) % 50 == 0 or k + 1 == len(tasks):
        R = pd.DataFrame(rows)
        cur = R[R.Variant == "4df|ldgraph|cell3"].groupby("BetaHid").AnyFalse.mean().round(3).to_dict()
        log("%d / %d replicates | FWER so far (4df, LD graph) %s" % (k + 1, len(tasks), cur))
        R.to_csv(os.path.join(OUT, "null_reps.csv"), index=False)
        pd.DataFrame(false_rows).to_csv(os.path.join(OUT, "null_false_pairs.csv"), index=False)
        pd.DataFrame(qq_rows).to_csv(os.path.join(OUT, "null_qq_sample.csv"), index=False)


if JOBS > 1:
    with mp.get_context("fork").Pool(JOBS) as pool:
        for k, res in enumerate(pool.imap_unordered(run_rep, tasks, chunksize=4)):
            collect(res, k)
else:
    for k, t_ in enumerate(tasks):
        collect(run_rep(t_), k)

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "null_reps.csv"), index=False)
F = []
for (hid, var), g in R.groupby(["BetaHid", "Variant"]):
    k, m = int(g.AnyFalse.sum()), len(g)
    lo, hi = iv.clopper_pearson(k, m)
    F.append({"BetaHid": hid, "Variant": var, "Reps": m, "FalseReps": k, "FWER": k / m,
              "CI_low": lo, "CI_high": hi, "MeanSelected": g.Selected.mean()})
F = pd.DataFrame(F)
F.to_csv(os.path.join(OUT, "null_fwer.csv"), index=False)
pd.DataFrame(false_rows).to_csv(os.path.join(OUT, "null_false_pairs.csv"), index=False)
pd.DataFrame(qq_rows).to_csv(os.path.join(OUT, "null_qq_sample.csv"), index=False)
pd.DataFrame({"p": np.concatenate(allp)}).to_csv(os.path.join(OUT, "null_pvalues_M3.csv.gz"), index=False)
pd.set_option("display.width", 200)
print("\nFWER under the null (BH q<0.05 per replicate; nominal 0.05):\n", F.round(4).to_string(index=False))
if false_rows:
    FR = pd.DataFrame(false_rows)
    print("\nFalse selections (LD-filtered tests): %d" % len(FR))
    print(FR.groupby("Test")[["SameChr", "MHC_A", "MHC_B", "MinCell", "MaxR2WithCausal",
                              "p_asymptotic_4df", "p_bootstrap_4df"]].median().round(4).to_string())
    print("Bootstrap p > 0.001 for %.1f%% of false selections" % (100 * (FR.p_bootstrap_4df > 1e-3).mean()))
log("done; outputs in", OUT)
