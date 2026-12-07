# ================================================================
# 20_runtime.py : runtime and memory of the main pipeline steps on the AS data
#
# Times each step once on the full QC'd data (1,884 x 10,042) and records the
# peak resident memory of the process after each step. Optional steps need
# xgboost (SHAP) or the PLINK 1.9 binary (exhaustive scan; set PLINK=./plink).
#
# Output: outputs/runtime/runtime.csv
#   !PLINK=./plink python scripts/20_runtime.py 2>&1 | tee logs/20_runtime.log
# ================================================================
import os, time, resource, platform, tempfile, warnings
import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2

from phantomepi import epi_methods as em
from phantomepi import indiv as iv
from phantomepi import plinkio as pk

warnings.filterwarnings("ignore")
DATA = os.environ.get("AS_DATA", "data/snp_dataset_autosomal_clean.csv")
ANN = os.environ.get("AS_ANN", "data/snp_annotation.csv")
OUT = os.environ.get("RT_OUT", "outputs/runtime")
PLINK = os.environ.get("PLINK", "")
os.makedirs(OUT, exist_ok=True)
rows = []


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0     # Linux: kB -> MB


def step(name, fn):
    t = time.time()
    out = fn()
    dt = time.time() - t
    rows.append({"Step": name, "Seconds": round(dt, 2), "PeakMemoryMB": round(peak_mb(), 1)})
    print("%-55s %9.2f s   peak %8.1f MB" % (name, dt, peak_mb()), flush=True)
    return out


print("CPU cores: %s | %s" % (os.cpu_count(), platform.platform()))
X, y, names = step("Load and QC-filter genotypes", lambda: iv.load_genotypes(DATA))
CHR, POS = iv.load_annotation(ANN, names)
mhc = iv.mhc_mask(CHR, POS)
n, p = X.shape
PCS = step("Principal components (10, non-MHC SNPs)", lambda: iv.principal_components(X, 10, ~mhc))
groups = step("LD-graph regions (r2 > 0.05, all %d SNPs)" % p, lambda: em.ld_groups(X, 0.05))
s_, _ = chi2(X, y)
order = np.argsort(np.nan_to_num(s_))[::-1]
cand = step("Chi2 screening + region-capped candidates", lambda: em.select_candidates(order, groups, 200, 20))
Gc = X[:, cand]
ia, ib, tot, pos, valid = step("3x3 tables for %d candidate pairs" % (200 * 199 // 2), lambda: em.prepare_pairs(Gc, y))
v = np.where(valid)[0]
step("4-df LRT on %d testable pairs" % len(v), lambda: em.lrt_4df(tot[v], pos[v]))
step("1-df LRT on %d testable pairs" % len(v), lambda: em.lrt_1df(tot[v], pos[v]))
step("M1b bootstrap (200 draws) on %d pairs" % len(v),
     lambda: iv.bootstrap_z_pvalues(tot[v], pos[v], "synergy", 200, np.random.default_rng(1)))
step("M4 tree co-occurrence", lambda: em.m4_tree(Gc, y, ia, ib))
if em.HAS_XGB:
    step("M6 XGBoost + SHAP interaction (600 individuals)", lambda: em.m6_shap(Gc, y, ia, ib, np.random.RandomState(1)))
step("M5 L1 on products", lambda: em.m5_l1(Gc, y, ia, ib, valid))
mk = np.where(mhc)[0]
sig = step("Stepwise MHC signals (score tests)",
           lambda: iv.stepwise_signals(X[:, mk], y, np.column_stack([np.ones(n), PCS]), 0.05 / len(mk), 10))
cov = np.column_stack([PCS] + [X[:, mk[j]] for j, _ in sig]) if sig else PCS
tr = np.where(valid & (CHR[cand[ia]] != CHR[cand[ib]]))[0]
step("M7 covariate-adjusted 4-df LRT on %d trans pairs" % len(tr),
     lambda: iv.pair_lrt_individual(Gc, ia[tr], ib[tr], y, cov, "4df"))
if PLINK:
    d = tempfile.mkdtemp(prefix="rt_plink_")
    step("Write PLINK fileset", lambda: pk.write_bed(X, os.path.join(d, "as"), names, CHR, POS, y))
    step("PLINK BOOST on all %d SNP pairs (%d threads)" % (p * (p - 1) // 2, os.cpu_count() or 1),
         lambda: pk.run_epistasis(PLINK, os.path.join(d, "as"), os.path.join(d, "boost"), "boost",
                                  epi1=1e-4, threads=os.cpu_count() or 1))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "runtime.csv"), index=False)
print("\nTotal %.1f s; peak memory %.0f MB" % (R.Seconds.sum(), R.PeakMemoryMB.max()))
