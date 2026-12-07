# ================================================================
# 16_semi_factorial_v2.py : semi-synthetic factorial benchmark, second version
#
# Changes from 11_semi_factorial.py:
#   * one power definition: fraction of planted pairs whose two SNPs were selected
#     as a pair (exact), for EVERY selecting method
#   * AUPRC for every method computed on the SAME eligible set of pairs
#     (testable and kept by the exclusion rule); denominator = true pairs in that set
#   * extra variants: 4-df and 1-df tests with at least 10 samples per cell
#   * optional exhaustive, screening-free inter-chromosomal arm (PLINK 1.9
#     --fast-epistasis boost on all SNPs; BH and Bonferroni over all trans pairs)
#   * summaries with uncertainty: Clopper-Pearson CIs for FWER and power,
#     bootstrap CIs (over replicates) for AUPRC, and paired AUPRC differences
#     against the 4-df test under the same exclusion rule
#
# Outputs (outputs/semi_v2/):
#   semi_v2_reps.csv, semi_v2_summary.csv, semi_v2_paired_auprc.csv,
#   semi_v2_power_decomp.csv, semi_v2_power_summary.csv
#
# Main run (100 replicates; ML methods only with none / LD graph / trans-only):
#   !SEMI_REPS=100 python scripts/16_semi_factorial_v2.py 2>&1 | tee logs/16_semi_v2.log
# Exhaustive arm only (needs PLINK 1.9; S0 and S2-S5 by default):
#   !SEMI_ONLY_EXH=1 PLINK=./plink SEMI_REPS=100 SEMI_OUT=outputs/semi_v2_exh \
#      python scripts/16_semi_factorial_v2.py 2>&1 | tee logs/16_semi_v2_exh.log
# ================================================================
import os, time, warnings, tempfile
JOBS = int(os.environ.get("SEMI_JOBS", str(os.cpu_count() or 1)))
if JOBS > 1:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

from phantomepi import epi_methods as em
from phantomepi import indiv as iv
from phantomepi import plinkio as pk

warnings.filterwarnings("ignore")
DATA = os.environ.get("AS_DATA", "data/snp_dataset_autosomal_clean.csv")
ANN = os.environ.get("AS_ANN", "data/snp_annotation.csv")
OUT = os.environ.get("SEMI_OUT", "outputs/semi_v2")
REPS = int(os.environ.get("SEMI_REPS", "100"))
SCEN = os.environ.get("SEMI_SCEN",
                      "S0:3:0:dom,S1:3:1.2:dom,S2:0:1.2:dom,S3:1:0.5:dom,S4:1:0.5:add,S5:1:0.5:xor")
FILTERS = os.environ.get("SEMI_FILTERS", "none,ldgraph,dist_1Mb,dist_5Mb,trans_only").split(",")
ML_FILTERS = os.environ.get("SEMI_ML_FILTERS", "none,ldgraph,trans_only").split(",")
RUN_M7 = os.environ.get("SEMI_M7", "1") == "1"
RUN_ML = os.environ.get("SEMI_ML", "1") == "1"
ONLY_EXH = os.environ.get("SEMI_ONLY_EXH", "0") == "1"
PLINK = os.environ.get("PLINK", "")
RUN_EXH = bool(PLINK) and (ONLY_EXH or os.environ.get("SEMI_EXH", "0") == "1")
EXH_SCEN = os.environ.get("SEMI_EXH_SCEN", "S0,S2,S3,S4,S5").split(",")
N_CAND, CAP, LD_R2 = 200, 20, 0.05
TRUE_WIN, CIS_WIN = 1e6, 5e6
B_BOOT = int(os.environ.get("SEMI_BOOT", "200"))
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
epi_pool = np.where(~mhc & (maf >= 0.10) & (CHR != "NA"))[0]
PCS = iv.principal_components(X, 10, ~mhc)
mhc_idx = np.where(mhc)[0]
Zm = (X[:, mhc] - X[:, mhc].mean(0)) / (X[:, mhc].std(0) + 1e-8)
Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
er, ec = [], []
for s in range(0, p, 1000):
    cc = (Z[:, s:s + 1000].T @ Z) / n
    i, j = np.where(cc * cc > LD_R2)
    m = i + s < j
    er.append(i[m] + s); ec.append(j[m])
er, ec = np.concatenate(er), np.concatenate(ec)
del Z
name_to_idx = {s: k for k, s in enumerate(names)}
SCRATCH = tempfile.mkdtemp(prefix="semi_v2_plink_")   # local disk, not Drive (faster)
BFILE = os.path.join(SCRATCH, "all_snps")
if RUN_EXH:
    pk.write_bed(X, BFILE, names, CHR, POS)
    log("PLINK fileset written for the exhaustive arm: %s" % BFILE)
log("samples %d | SNPs %d | MHC %d | reps %d | exhaustive arm %s | only exhaustive %s"
    % (n, p, mhc.sum(), REPS, RUN_EXH, ONLY_EXH))


def components(removed):
    keep = np.ones(p, bool); keep[list(removed)] = False
    mm = keep[er] & keep[ec]
    return connected_components(coo_matrix((np.ones(mm.sum()), (er[mm], ec[mm])), shape=(p, p)),
                                directed=False)[1]


def interaction_term(a, b, form):
    if form == "dom":
        return ((a > 0) & (b > 0)).astype(float)
    if form == "rec":
        return ((a == 2) & (b == 2)).astype(float)
    if form == "xor":
        return ((a > 0) ^ (b > 0)).astype(float)
    za, zb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    return za * zb


def classify_idx(A, B, planted):
    """true / cis status of SNP pairs given as global SNP indices."""
    c1, c2, q1, q2 = CHR[A], CHR[B], POS[A], POS[B]
    cis = (c1 == c2) & (np.abs(q1 - q2) < CIS_WIN)
    true = np.zeros(len(A), bool)
    for a, b in planted:
        for u, v in ((a, b), (b, a)):
            true |= ((c1 == CHR[u]) & (np.abs(q1 - POS[u]) < TRUE_WIN) &
                     (c2 == CHR[v]) & (np.abs(q2 - POS[v]) < TRUE_WIN))
    return true, cis


def avg_precision(order, true, n_true):
    if n_true == 0:
        return np.nan
    t = true[np.asarray(order, dtype=int)]
    hits = np.cumsum(t)
    return float(np.sum(hits[t] / (np.where(t)[0] + 1)) / n_true)


def bh_select(pv, mask, alpha=0.05):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return set(), []
    return set(idx[em.bh(pv[idx]) < alpha]), list(idx[np.argsort(pv[idx])])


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
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return set(), []
    pb = iv.bootstrap_z_pvalues(tot[idx], pos[idx], "synergy", B_BOOT, np.random.default_rng(rng.randint(1e9)))
    return set(idx[em.bh(pb) < 0.05]), list(idx[np.argsort(pb)])


def exhaustive(y, removed, planted, rep, sname):
    """Screening-free scan of all inter-chromosomal pairs with PLINK --fast-epistasis boost."""
    tmp = tempfile.mkdtemp(dir=SCRATCH)
    ph, ex, out = os.path.join(tmp, "y.txt"), os.path.join(tmp, "excl.txt"), os.path.join(tmp, "res")
    pk.write_pheno(y, ph)
    with open(ex, "w") as f:
        f.write("\n".join(names[sorted(removed)]) + "\n")
    E = pk.run_epistasis(PLINK, BFILE, out, "boost", pheno=ph, exclude=ex, epi1=1e-4, threads=1)
    keep = np.ones(p, bool); keep[list(removed)] = False
    m_trans = pk.n_trans_pairs(CHR[keep])
    a = np.array([name_to_idx.get(s, -1) for s in E["SNP1"]]); b = np.array([name_to_idx.get(s, -1) for s in E["SNP2"]])
    ok = (a >= 0) & (b >= 0)
    a, b, pv = a[ok], b[ok], E["P"].astype(float).values[ok]
    tr = (CHR[a] != CHR[b]) & (CHR[a] != "NA") & (CHR[b] != "NA")
    a, b, pv = a[tr], b[tr], pv[tr]
    true, cis = classify_idx(a, b, planted)
    res = {}
    if len(pv):
        o = np.argsort(pv)
        ranks = np.arange(1, len(pv) + 1)
        passed = pv[o] <= 0.05 * ranks / m_trans
        kmax = ranks[passed].max() if passed.any() else 0
        res["EX_trans_BH"] = set(o[:kmax])
        res["EX_trans_Bonf"] = set(np.where(pv <= 0.05 / m_trans)[0])
    else:
        res["EX_trans_BH"], res["EX_trans_Bonf"] = set(), set()
    rows = []
    pset = {tuple(sorted(pp)) for pp in planted}
    for mname, sel in res.items():
        sel = np.array(sorted(sel), dtype=int)
        k = len(sel); nt = int(true[sel].sum()) if k else 0
        hits = {tuple(sorted((a[i], b[i]))) for i in sel} & pset
        rows.append({"Filter": "exhaustive_trans", "Method": mname, "Selected": k, "SelCis": 0, "SelTrue": nt,
                     "FDR": (k - nt) / k if k else 0.0, "AnyFalse": float(k - nt > 0),
                     "PlantedHit": len(hits), "Planted": len(planted),
                     "Power": len(hits) / len(planted) if planted else np.nan,
                     "Top10True": np.nan, "Top10Cis": np.nan, "AUPRC": np.nan, "Tested": m_trans})
    for f_ in os.listdir(tmp):
        os.remove(os.path.join(tmp, f_))
    os.rmdir(tmp)
    return rows, res, (a, b)


def run_rep(task):
    si, spec, rep = task
    sname, hid, epi, form = spec.split(":")
    hid, epi = float(hid), float(epi)
    rows, prow = [], []
    rng = np.random.RandomState(16000 + 100 * si + rep)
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
    base = {"Scenario": sname, "Form": form, "BetaHid": hid, "BetaEpi": epi, "Rep": rep + 1, "IntVarShare": var_int}

    ex_sel, ex_pairs = None, None
    if RUN_EXH and sname in EXH_SCEN:
        er_rows, ex_sel, ex_pairs = exhaustive(y, removed, planted, rep, sname)
        rows += [dict(base, **r) for r in er_rows]
    if ONLY_EXH:
        if ex_sel is not None:
            a, b = ex_pairs
            for pi_, (u, v) in enumerate(planted):
                hit = {tuple(sorted((a[i], b[i]))) for i in ex_sel["EX_trans_BH"]}
                prow.append(dict(base, Pair=pi_ + 1, SelEX=tuple(sorted((u, v))) in hit))
        return rows, prow

    groups = components(removed)
    kept = np.array([j for j in range(p) if j not in removed])
    s_, _ = chi2(X[:, kept], y)
    order = kept[np.argsort(np.nan_to_num(s_))[::-1]]
    cand = em.select_candidates(order, groups, N_CAND, CAP)
    Gc = X[:, cand]
    ia, ib, tot, pos, valid = em.prepare_pairs(Gc, y)
    true, cis = classify_idx(cand[ia], cand[ib], planted)
    mincell = tot.min(1)
    masks = {k: v for k, v in iv.pair_filters(cand, ia, ib, CHR, POS, groups).items() if k in FILTERS}
    pos_in = {c: k for k, c in enumerate(cand)}
    lookup = {(a, b): k for k, (a, b) in enumerate(zip(ia, ib))}
    planted_k = []
    for a, b in planted:
        if a in pos_in and b in pos_in:
            planted_k.append(lookup.get(tuple(sorted((pos_in[a], pos_in[b])))))
        else:
            planted_k.append(None)

    p4, p1 = np.ones(len(ia)), np.ones(len(ia))
    v = np.where(valid)[0]
    p4[v] = em.lrt_4df(tot[v], pos[v]); p1[v] = em.lrt_1df(tot[v], pos[v])
    p7, p7b = np.ones(len(ia)), np.ones(len(ia))
    if RUN_M7 and "ldgraph" in masks:
        mk = [j for j in mhc_idx if j not in removed]
        sig = iv.stepwise_signals(X[:, mk], y, np.column_stack([np.ones(n), PCS]), 0.05 / max(len(mk), 1), 10)
        cov = np.column_stack([PCS] + [X[:, mk[j]] for j, _ in sig]) if sig else PCS
        t7 = np.where(valid & masks["ldgraph"])[0]
        p7[t7] = iv.pair_lrt_individual(Gc, ia[t7], ib[t7], y, cov, "4df")
        p7b[t7] = iv.pair_lrt_individual(Gc, ia[t7], ib[t7], y, cov, "1df")
    ml = {}
    if RUN_ML:
        ml["M4"] = em.m4_tree(Gc, y, ia, ib)[0]
        if em.HAS_XGB:
            ml["M6"] = em.m6_shap(Gc, y, ia, ib, rng)[0]

    sel_ld = {}
    for fname, fm in masks.items():
        elig = valid & fm                                   # identical eligible set for all methods
        n_true = int(true[elig].sum())
        res = {"M2_4df": bh_select(p4, elig), "M3b_1df": bh_select(p1, elig),
               "M2_4df_cell10": bh_select(p4, elig & (mincell >= 10)),
               "M3b_1df_cell10": bh_select(p1, elig & (mincell >= 10))}
        if RUN_M7 and fname == "ldgraph":
            res["M7_4df_cov"] = bh_select(p7, elig)
            res["M7b_1df_cov"] = bh_select(p7b, elig)
        if RUN_ML and fname in ML_FILTERS:
            r1 = em.m1_ig_perm(Gc, y, ia, ib, elig, tot, pos, rng)
            res["M1_perm"] = (r1[1], r1[0])
            res["M1b_boot"] = m1b(tot, pos, elig, rng)
            r5 = em.m5_l1(Gc, y, ia, ib, elig)
            res["M5_fixedC"] = (r5[1], r5[0])
            res["M5cv"] = m5cv(Gc, y, ia, ib, elig, rng)
        if fname == "ldgraph":
            sel_ld = {k_: s_ for k_, (s_, _) in res.items()}
        for mname, (sel, rank) in res.items():
            sel_a = np.asarray(sorted(sel), dtype=int)
            k = len(sel_a); nt = int(true[sel_a].sum()) if k else 0
            hits = sum(1 for kk in planted_k if kk is not None and kk in sel)
            rank = [i for i in rank if elig[i]]
            top = np.asarray(rank[:10], dtype=int)
            rows.append(dict(base, Filter=fname, Method=mname, Selected=k, SelCis=int(cis[sel_a].sum()) if k else 0,
                             SelTrue=nt, FDR=(k - nt) / k if k else 0.0, AnyFalse=float(k - nt > 0),
                             PlantedHit=hits, Planted=len(planted),
                             Power=hits / len(planted) if planted else np.nan,
                             Top10True=int(true[top].sum()) if len(top) else 0,
                             Top10Cis=int(cis[top].sum()) if len(top) else 0,
                             AUPRC=avg_precision(rank, true, n_true), Tested=int(elig.sum())))
        if fname in ML_FILTERS:
            for mname, rank in ml.items():
                rank = [i for i in rank if elig[i]]
                top = np.asarray(rank[:10], dtype=int)
                rows.append(dict(base, Filter=fname, Method=mname, Top10True=int(true[top].sum()) if len(top) else 0,
                                 Top10Cis=int(cis[top].sum()) if len(top) else 0,
                                 AUPRC=avg_precision(rank, true, n_true), Tested=int(elig.sum())))

    for pi_, (a, b) in enumerate(planted):
        k = planted_k[pi_]
        d = dict(base, Pair=pi_ + 1, MAF_A=float(maf[a]), MAF_B=float(maf[b]))
        d["InCandidates"] = a in pos_in and b in pos_in
        d["Testable"] = bool(k is not None and valid[k])
        d["Cell10"] = bool(k is not None and valid[k] and mincell[k] >= 10)
        d["KeptLD"] = bool(k is not None and masks.get("ldgraph", valid)[k])
        for mname in ("M2_4df", "M3b_1df", "M2_4df_cell10", "M3b_1df_cell10", "M7_4df_cov", "M1b_boot", "M5cv"):
            d["Sel_" + mname] = bool(k is not None and k in sel_ld.get(mname, set()))
        if ex_sel is not None:
            a_, b_ = ex_pairs
            hit = {tuple(sorted((a_[i], b_[i]))) for i in ex_sel["EX_trans_BH"]}
            d["Sel_EX_trans_BH"] = tuple(sorted((a, b))) in hit
        prow.append(d)
    log("%s rep %d done" % (sname, rep + 1))
    return rows, prow


tasks = [(si, spec, rep) for si, spec in enumerate(SCEN.split(",")) for rep in range(REPS)
         if not ONLY_EXH or spec.split(":")[0] in EXH_SCEN]
rows, prow = [], []
log("running %d replicates on %d processes" % (len(tasks), JOBS))


def save():
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "semi_v2_reps.csv"), index=False)
    pd.DataFrame(prow).to_csv(os.path.join(OUT, "semi_v2_power_decomp.csv"), index=False)


if JOBS > 1:
    with mp.get_context("fork").Pool(JOBS) as pool:
        for k, (r_, p_) in enumerate(pool.imap_unordered(run_rep, tasks)):
            rows += r_; prow += p_
            if (k + 1) % 10 == 0 or k + 1 == len(tasks):
                save(); log("%d / %d replicates done" % (k + 1, len(tasks)))
else:
    for k, t_ in enumerate(tasks):
        r_, p_ = run_rep(t_)
        rows += r_; prow += p_
        save()

# ------------------------------------------------------------------ summaries with uncertainty
R = pd.DataFrame(rows)
bs = np.random.default_rng(1)


def boot_ci(x, B=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    m = bs.choice(x, (B, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


S = []
for key, g in R.groupby(["Scenario", "Form", "BetaHid", "BetaEpi", "Filter", "Method"]):
    d = dict(zip(["Scenario", "Form", "BetaHid", "BetaEpi", "Filter", "Method"], key))
    d["Reps"] = len(g)
    if g["Selected"].notna().any():
        k = int(g.AnyFalse.sum()); lo, hi = iv.clopper_pearson(k, len(g))
        d.update(Selected=g.Selected.mean(), SelCis=g.SelCis.mean(), FWER=k / len(g), FWER_lo=lo, FWER_hi=hi)
        if g.Planted.sum() > 0:
            h_, t_ = int(g.PlantedHit.sum()), int(g.Planted.sum()); lo, hi = iv.clopper_pearson(h_, t_)
            d.update(Power=h_ / t_, Power_lo=lo, Power_hi=hi, PlantedPairs=t_)
    d.update(Top10Cis=g.Top10Cis.mean(), Top10True=g.Top10True.mean())
    au = g.AUPRC.values.astype(float)
    if np.isfinite(au).any():
        lo, hi = boot_ci(au)
        d.update(AUPRC=np.nanmean(au), AUPRC_lo=lo, AUPRC_hi=hi, AUPRC_reps=int(np.isfinite(au).sum()))
    S.append(d)
S = pd.DataFrame(S)
S.to_csv(os.path.join(OUT, "semi_v2_summary.csv"), index=False)

Pr = []
for (sc, fl), g in R[R.AUPRC.notna()].groupby(["Scenario", "Filter"]):
    ref = g[g.Method == "M2_4df"].set_index("Rep").AUPRC
    for mname, gm in g.groupby("Method"):
        if mname == "M2_4df":
            continue
        d_ = (gm.set_index("Rep").AUPRC - ref).dropna()
        if len(d_) < 2:
            continue
        lo, hi = boot_ci(d_.values)
        Pr.append({"Scenario": sc, "Filter": fl, "Method": mname, "vs": "M2_4df (M3 under LD graph)",
                   "PairedReps": len(d_), "MeanDiff": d_.mean(), "CI_lo": lo, "CI_hi": hi})
Pr = pd.DataFrame(Pr)
Pr.to_csv(os.path.join(OUT, "semi_v2_paired_auprc.csv"), index=False)

if prow:
    Pd = pd.DataFrame(prow)
    cols = [c for c in Pd.columns if c in ("InCandidates", "Testable", "Cell10", "KeptLD") or c.startswith("Sel")]
    PS = Pd.groupby(["Scenario", "Form", "BetaHid", "BetaEpi"])[cols + [c for c in ("IntVarShare",) if c in Pd]].mean()
    PS["PlantedPairs"] = Pd.groupby(["Scenario", "Form", "BetaHid", "BetaEpi"]).size()
    PS.to_csv(os.path.join(OUT, "semi_v2_power_summary.csv"))
    print("\nPower decomposition (fraction of planted pairs):\n", PS.round(3).to_string())
pd.set_option("display.width", 250)
show = S[S.Filter.isin(["ldgraph", "none", "dist_1Mb", "exhaustive_trans"])]
cols = [c for c in ["Scenario", "Filter", "Method", "Selected", "FWER", "FWER_lo", "FWER_hi", "Power", "Power_lo",
                    "Power_hi", "Top10Cis", "AUPRC", "AUPRC_lo", "AUPRC_hi"] if c in show]
print("\nSummary:\n", show[cols].round(3).to_string(index=False))
if len(Pr):
    print("\nPaired AUPRC differences vs the 4-df test (same exclusion rule):\n", Pr.round(3).to_string(index=False))
log("done; outputs in", OUT)
