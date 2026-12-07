# ================================================================
# 11_semi_factorial.py : revision analyses on real genotypes (semi-synthetic)
#
# Answers reviewer concerns 2, 3, 4, 6 and 7:
#   * factorial  method x filter  {none, LD graph, distance 1/5/10 Mb, trans-only}
#   * LD-graph regions RECOMPUTED after removing the causal SNP and its proxies
#   * tuned / corrected comparators:
#       M1b  synergy with a parametric-bootstrap null under the main-effects model
#       M5cv L1 on products with the penalty chosen by 3-fold CV
#   * individual-level covariate-adjusted test (M7 4-df, M7b 1-df):
#       genotypic main effects + 10 PCs + MHC conditional signals selected
#       in each replicate by forward score tests
#   * power decomposition for every planted pair:
#       in candidate set -> testable (cell filter) -> kept by LD filter -> selected
#   * interaction forms (dom, add, rec, xor) and realistic effect sizes
#   * ranking quality: average precision (AUPRC) of planted pairs over each ranking
#
# Inputs : data/snp_dataset_autosomal_clean.csv, data/snp_annotation.csv
# Outputs: outputs/semi_factorial/{semi_fact_reps.csv, semi_fact_summary.csv,
#          semi_power_decomp.csv, semi_power_summary.csv}
#
# Scenarios: SEMI_SCEN="name:beta_hid:beta_epi:form,..."   (form: dom|add|rec|xor)
# Typical Colab call (several hours for the default grid; use SEMI_REPS=5 to test):
#   !SEMI_REPS=50 python scripts/11_semi_factorial.py 2>&1 | tee logs/11_semi_factorial.log
# ================================================================
import os, time, warnings
JOBS = int(os.environ.get("SEMI_JOBS", str(os.cpu_count() or 1)))
if JOBS > 1:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

from phantomepi import epi_methods as em
from phantomepi import indiv as iv

warnings.filterwarnings("ignore")
DATA = os.environ.get("AS_DATA", "data/snp_dataset_autosomal_clean.csv")
ANN = os.environ.get("AS_ANN", "data/snp_annotation.csv")
OUT = os.environ.get("SEMI_OUT", "outputs/semi_factorial")
REPS = int(os.environ.get("SEMI_REPS", "30"))
SCEN = os.environ.get("SEMI_SCEN",
                      "S0:3:0:dom,S1:3:1.2:dom,S2:0:1.2:dom,S3:1:0.5:dom,S4:1:0.5:add,S5:1:0.5:xor")
ML_FILTERS = os.environ.get("SEMI_ML_FILTERS", "none,ldgraph,trans_only").split(",")
FILTERS = os.environ.get("SEMI_FILTERS", "none,ldgraph,dist_1Mb,dist_5Mb,dist_10Mb,trans_only").split(",")
RUN_M7 = os.environ.get("SEMI_M7", "1") == "1"
RUN_ML = os.environ.get("SEMI_ML", "1") == "1"          # M1/M1b/M4/M5/M5cv/M6
N_CAND, CAP, LD_R2 = 200, 20, 0.05
TRUE_WIN, CIS_WIN = 1e6, 5e6
B_BOOT = int(os.environ.get("SEMI_BOOT", "200"))
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


# ------------------------------------------------------------------ data
X, _, names = iv.load_genotypes(DATA)
CHR, POS = iv.load_annotation(ANN, names)
n, p = X.shape
mhc = iv.mhc_mask(CHR, POS)
maf = np.minimum(X.mean(0) / 2, 1 - X.mean(0) / 2)
hid_pool = np.where(mhc & (maf >= 0.05) & (maf <= 0.25))[0]
epi_pool = np.where(~mhc & (maf >= 0.10) & (CHR != "NA"))[0]
PCS = iv.principal_components(X, 10, ~mhc)
mhc_idx = np.where(mhc)[0]
Zm = (X[:, mhc] - X[:, mhc].mean(0)) / (X[:, mhc].std(0) + 1e-8)
log("samples %d | SNPs %d | MHC %d | hidden pool %d | epi pool %d | XGBoost %s"
    % (n, p, mhc.sum(), len(hid_pool), len(epi_pool), em.HAS_XGB))

# LD-graph edges once; components recomputed per replicate without removed SNPs
Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
er, ec = [], []
for s in range(0, p, 1000):
    cc = (Z[:, s:s + 1000].T @ Z) / n
    i, j = np.where(cc * cc > LD_R2)
    m = i + s < j
    er.append(i[m] + s); ec.append(j[m])
er, ec = np.concatenate(er), np.concatenate(ec)
del Z
log("LD-graph edges: %d" % len(er))


def components(removed):
    keep = np.ones(p, bool); keep[list(removed)] = False
    m = keep[er] & keep[ec]
    g = connected_components(coo_matrix((np.ones(m.sum()), (er[m], ec[m])), shape=(p, p)),
                             directed=False)[1]
    return g


def interaction_term(a, b, form):
    if form == "dom":
        return ((a > 0) & (b > 0)).astype(float)
    if form == "rec":
        return ((a == 2) & (b == 2)).astype(float)
    if form == "xor":
        return ((a > 0) ^ (b > 0)).astype(float)
    za, zb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    return za * zb                                          # "add": product of standardised dosages


def classify(cand, ia, ib, planted):
    c, q = CHR[cand], POS[cand]
    cis = (c[ia] == c[ib]) & (np.abs(q[ia] - q[ib]) < CIS_WIN)
    true = np.zeros(len(ia), bool)
    for a, b in planted:
        for u, v in ((a, b), (b, a)):
            ok = ((c[ia] == CHR[u]) & (np.abs(q[ia] - POS[u]) < TRUE_WIN) &
                  (c[ib] == CHR[v]) & (np.abs(q[ib] - POS[v]) < TRUE_WIN))
            true |= ok
    return true, cis


def avg_precision(order, true):
    if true.sum() == 0:
        return np.nan
    t = true[np.asarray(order)]
    hits = np.cumsum(t)
    return float(np.sum(hits[t] / (np.where(t)[0] + 1)) / true.sum())


def selection_metrics(sel, true, cis, planted_any):
    sel = np.asarray(sorted(sel), dtype=int)
    k = len(sel)
    nt = int(true[sel].sum()) if k else 0
    return {"Selected": k, "SelCis": int(cis[sel].sum()) if k else 0, "SelTrue": nt,
            "FDR": (k - nt) / k if k else 0.0, "AnyFalse": float(k - nt > 0),
            "Power": nt / max(true.sum(), 1) if planted_any else np.nan}


def ranking_metrics(order, true, cis, mask):
    order = [i for i in order if mask[i]]
    top = np.asarray(order[:10], dtype=int)
    return {"Top10True": int(true[top].sum()) if len(top) else 0,
            "Top10Cis": int(cis[top].sum()) if len(top) else 0,
            "AUPRC": avg_precision(order, true)}


def bh_select(pv, mask, alpha=0.05):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return set(), []
    q = em.bh(pv[idx])
    return set(idx[q < alpha]), list(idx[np.argsort(pv[idx])])


def m5cv(Gc, y, ia, ib, mask, rng):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return set(), []
    P = Gc[:, ia[idx]] * Gc[:, ib[idx]]
    F = StandardScaler().fit_transform(np.hstack([Gc, P]))
    lr = LogisticRegressionCV(Cs=[0.01, 0.05, 0.2], cv=3, penalty="l1", solver="liblinear",
                              scoring="roc_auc", max_iter=2000, random_state=int(rng.randint(1e6)))
    lr.fit(F, y)
    coef = np.abs(lr.coef_[0][Gc.shape[1]:])
    return set(idx[coef > 0]), list(idx[np.argsort(-coef)])


def m1b(tot, pos, mask, rng):
    """Synergy tested against a parametric bootstrap under the main-effects model
    (null: no interaction given both main effects), BH across all tested pairs."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return set(), []
    pb = iv.bootstrap_z_pvalues(tot[idx], pos[idx], "synergy", B_BOOT, np.random.default_rng(rng.randint(1e9)))
    return set(idx[em.bh(pb) < 0.05]), list(idx[np.argsort(pb)])


# ------------------------------------------------------------------ one replicate
def run_rep(task):
    si, spec, rep = task
    sname, hid, epi, form = spec.split(":")
    hid, epi = float(hid), float(epi)
    rows, prow = [], []
    rng = np.random.RandomState(11000 + 100 * si + rep)
    h = rng.choice(hid_pool)
    zh = (X[:, h] - X[:, h].mean()) / (X[:, h].std() + 1e-8)
    removed = set(mhc_idx[((Zm.T @ zh) / n) ** 2 > 0.5]) | {h}
    carrier = (X[:, h] > 0).astype(float)
    chosen = []
    while len(chosen) < 9:
        j = rng.choice(epi_pool)
        if all(CHR[j] != CHR[c] for c in chosen[:4]) or len(chosen) >= 4:
            if all(CHR[j] != CHR[c] or abs(POS[j] - POS[c]) > 5e6 for c in chosen):
                chosen.append(j)
    pairs = [(chosen[0], chosen[1]), (chosen[2], chosen[3])]
    eta = hid * carrier + 0.3 * X[:, chosen[4:9]].sum(1)
    terms = [epi * interaction_term(X[:, a], X[:, b], form) for a, b in pairs]
    for tm in terms:
        eta = eta + tm
    var_int = float(np.mean([np.var(tm) for tm in terms]) / (np.var(eta) + np.pi ** 2 / 3)) if epi > 0 else 0.0
    eta = eta - np.median(eta)
    y = (rng.rand(n) < 1 / (1 + np.exp(-eta))).astype(int)
    planted = pairs if epi > 0 else []

    groups = components(removed)                         # recomputed after removal
    kept = np.array([j for j in range(p) if j not in removed])
    s_, _ = chi2(X[:, kept], y)
    order = kept[np.argsort(np.nan_to_num(s_))[::-1]]
    cand = em.select_candidates(order, groups, N_CAND, CAP)
    Gc = X[:, cand]
    ia, ib, tot, pos, valid = em.prepare_pairs(Gc, y)
    true, cis = classify(cand, ia, ib, planted)
    masks = iv.pair_filters(cand, ia, ib, CHR, POS, groups)
    masks = {k: v for k, v in masks.items() if k in FILTERS}

    p4, p1 = np.ones(len(ia)), np.ones(len(ia))
    v = np.where(valid)[0]
    p4[v] = em.lrt_4df(tot[v], pos[v]); p1[v] = em.lrt_1df(tot[v], pos[v])

    # individual-level, covariate-adjusted test on LD-filtered testable pairs
    p7, p7b, n_sig = np.ones(len(ia)), np.ones(len(ia)), 0
    if RUN_M7:
        mk = [j for j in mhc_idx if j not in removed]
        thr = 0.05 / max(len(mk), 1)
        sig = iv.stepwise_signals(X[:, mk], y, np.column_stack([np.ones(n), PCS]), thr, max_steps=10)
        n_sig = len(sig)
        cov = np.column_stack([PCS] + [X[:, mk[j]] for j, _ in sig]) if sig else PCS
        t7 = np.where(valid & masks.get("ldgraph", valid))[0]
        p7[t7] = iv.pair_lrt_individual(Gc, ia[t7], ib[t7], y, cov, "4df")
        p7b[t7] = iv.pair_lrt_individual(Gc, ia[t7], ib[t7], y, cov, "1df")

    ml = {}
    if RUN_ML:
        ml["M4"] = em.m4_tree(Gc, y, ia, ib)[0]
        if em.HAS_XGB:
            ml["M6"] = em.m6_shap(Gc, y, ia, ib, rng)[0]

    base = {"Scenario": sname, "Form": form, "BetaHid": hid, "BetaEpi": epi, "Rep": rep + 1,
            "IntVarShare": var_int, "MHCsignals": n_sig}
    for fname, fm in masks.items():
        res = {}
        res["M2_4df"] = bh_select(p4, valid & fm)
        res["M3b_1df"] = bh_select(p1, valid & fm)
        if RUN_M7 and fname == "ldgraph":
            fm7 = valid & masks.get("ldgraph", valid)          # M7 was run on LD-filtered pairs
            res["M7_4df_cov"] = bh_select(p7, fm7)
            res["M7b_1df_cov"] = bh_select(p7b, fm7)
        if RUN_ML:
            r1 = em.m1_ig_perm(Gc, y, ia, ib, valid & fm, tot, pos, rng)
            res["M1_perm"] = (r1[1], r1[0])
            res["M1b_boot"] = m1b(tot, pos, valid & fm, rng)
            r5 = em.m5_l1(Gc, y, ia, ib, valid & fm)
            res["M5_fixedC"] = (r5[1], r5[0])
            res["M5cv"] = m5cv(Gc, y, ia, ib, valid & fm, rng)
        for mname, (sel, rank) in res.items():
            r = dict(base, Filter=fname, Method=mname)
            r.update(selection_metrics(sel, true, cis, bool(planted)))
            r.update(ranking_metrics(rank, true, cis, np.ones(len(ia), bool)))
            rows.append(r)
        for mname, rank in ml.items():
            r = dict(base, Filter=fname, Method=mname)
            r.update(ranking_metrics(rank, true, cis, fm))
            rows.append(r)

    # power decomposition (exact planted SNPs)
    pos_in = {c: k for k, c in enumerate(cand)}
    lookup = {(a, b): k for k, (a, b) in enumerate(zip(ia, ib))}
    sel3 = bh_select(p4, valid & masks.get("ldgraph", valid))[0]
    sel3b = bh_select(p1, valid & masks.get("ldgraph", valid))[0]
    sel7 = bh_select(p7, valid & masks.get("ldgraph", valid))[0] if RUN_M7 else set()
    for pi_, (a, b) in enumerate(planted):
        d = dict(base, Pair=pi_ + 1, MAF_A=float(maf[a]), MAF_B=float(maf[b]))
        d["InCandidates"] = a in pos_in and b in pos_in
        k = lookup.get(tuple(sorted((pos_in.get(a, -1), pos_in.get(b, -1))))) if d["InCandidates"] else None
        d["Testable"] = bool(k is not None and valid[k])
        d["MinCell"] = float(tot[k].min()) if k is not None else np.nan
        d["KeptLD"] = bool(k is not None and masks.get("ldgraph", valid)[k])
        d["SelM3"] = bool(k in sel3) if k is not None else False
        d["SelM3b"] = bool(k in sel3b) if k is not None else False
        d["SelM7"] = bool(k in sel7) if k is not None else False
        d["p_M3"] = float(p4[k]) if k is not None else np.nan
        prow.append(d)
    log("%s rep %d | candidates in MHC %d | MHC signals %d" % (sname, rep + 1, mhc[cand].sum(), n_sig))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "semi_fact_reps.csv"), index=False)
    pd.DataFrame(prow).to_csv(os.path.join(OUT, "semi_power_decomp.csv"), index=False)

    return rows, prow


# ------------------------------------------------------------------ run (parallel over replicates)
tasks = [(si, spec, rep) for si, spec in enumerate(SCEN.split(",")) for rep in range(REPS)]
rows, prow = [], []
log("running %d replicates on %d processes" % (len(tasks), JOBS))
if JOBS > 1:
    with mp.get_context("fork").Pool(JOBS) as pool:
        it = pool.imap_unordered(run_rep, tasks)
        for k, (r_, p_) in enumerate(it):
            rows += r_; prow += p_
            if (k + 1) % 10 == 0 or k + 1 == len(tasks):
                pd.DataFrame(rows).to_csv(os.path.join(OUT, "semi_fact_reps.csv"), index=False)
                pd.DataFrame(prow).to_csv(os.path.join(OUT, "semi_power_decomp.csv"), index=False)
                log("%d / %d replicates done" % (k + 1, len(tasks)))
else:
    for k, t_ in enumerate(tasks):
        r_, p_ = run_rep(t_)
        rows += r_; prow += p_
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "semi_fact_reps.csv"), index=False)
        pd.DataFrame(prow).to_csv(os.path.join(OUT, "semi_power_decomp.csv"), index=False)

# ------------------------------------------------------------------ summaries
R = pd.DataFrame(rows)
num = ["Selected", "SelCis", "SelTrue", "FDR", "AnyFalse", "Power", "Top10True", "Top10Cis", "AUPRC"]
g = R.groupby(["Scenario", "Form", "BetaHid", "BetaEpi", "Filter", "Method"])[num]
S = g.mean().add_suffix("_mean").join(g.sem().add_suffix("_se")).join(g.size().rename("Reps")).reset_index()
S.to_csv(os.path.join(OUT, "semi_fact_summary.csv"), index=False)
if prow:
    Pd = pd.DataFrame(prow)
    PS = Pd.groupby(["Scenario", "Form", "BetaHid", "BetaEpi"])[
        ["InCandidates", "Testable", "KeptLD", "SelM3", "SelM3b", "SelM7", "MAF_A", "MAF_B", "IntVarShare"]].mean()
    PS.to_csv(os.path.join(OUT, "semi_power_summary.csv"))
    print("\nPower decomposition (fraction of planted pairs):\n", PS.round(3).to_string())
pd.set_option("display.width", 250)
show = S[S.Method.isin(["M2_4df", "M3b_1df", "M7_4df_cov", "M7b_1df_cov", "M4", "M6", "M5cv", "M1b_boot"])]
print("\nSummary (means):\n", show[["Scenario", "Filter", "Method", "Selected_mean", "SelCis_mean", "AnyFalse_mean",
                                     "Power_mean", "Top10Cis_mean", "AUPRC_mean"]].round(3).to_string(index=False))
log("done; outputs in", OUT)
