# ================================================================
# SIM-BENCH: phantom epistasis vs real epistasis, ground truth known
#
# Scenarios (genotypes with LD blocks; an untyped "B27-like" variant
# defined by a haplotype inside an MHC-like block):
#   S0_phantom_only    : strong untyped cis variant, NO epistasis
#   S1_epi_plus_phantom: same + 2 planted trans epistatic pairs
#   S2_epi_only        : 2 planted trans pairs, no untyped cis variant
#
# Methods (same candidate set = top-200 CHI2 SNPs, as in practice):
#   M1 IG-synergy + per-pair permutation      (naive information-theoretic)
#   M2 Saturated LRT adjusted for main effects + BH   (no cis filter)
#   M3 M2 + LD-graph cis filter  (evaluated pipeline; the identifier below keeps its original name)
#   M4 Tree split co-occurrence (GBM parent->child gain, xgbfi-like)
#   M5 L1-logistic on all pairwise products
#   M6 XGBoost SHAP interaction values (if xgboost is installed)
#
# Truth is region-level: a reported pair is TRUE if its two SNPs lie in
# the two regions of a planted pair; PHANTOM if both SNPs are in the
# same region (cis).
#
# Colab:  !SIM_REPS=50 python scripts/07_sim_synthetic.py 2>&1 | tee run_sim.log
# ================================================================

import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_selection import chi2
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

REPS = int(os.environ.get("SIM_REPS", "20"))
OUT = os.environ.get("SIM_OUT", "sim_bench_outputs")
N = int(os.environ.get("SIM_N", "1884"))
N_CAND = 200
TOPK = 10
ALPHA = 0.05
MIN_CELL = 3
LD_R2_MAX = 0.5
LD_GROUP_R2 = 0.05
os.makedirs(OUT, exist_ok=True)

SCENARIOS = {
    "S0_phantom_only":     dict(hidden=3.0, epi=0.0),
    "S1_epi_plus_phantom": dict(hidden=3.0, epi=1.2),
    "S2_epi_only":         dict(hidden=0.0, epi=1.2),
}

# ---------------------------------------------------------------- data
def haps(rng, n, m, rho):
    h = np.zeros((n, m), np.int8)
    h[:, 0] = rng.rand(n) < 0.3
    for j in range(1, m):
        flip = rng.rand(n) > rho
        h[:, j] = np.where(flip, rng.rand(n) < rng.uniform(.15, .5), h[:, j - 1])
    return h


def simulate(rng, hidden, epi, n=N, n_blocks=40, bsize=25, mhc_size=150):
    h1, h2 = haps(rng, n, mhc_size, 0.9), haps(rng, n, mhc_size, 0.9)
    H = ((h1[:, 70] & h1[:, 80]) + (h2[:, 70] & h2[:, 80])) > 0   # untyped haplotype
    mhc = np.delete(h1 + h2, [70, 80], 1)
    blocks = [haps(rng, n, bsize, 0.85) + haps(rng, n, bsize, 0.85) for _ in range(n_blocks)]
    G = np.hstack([mhc] + blocks).astype(np.float32)
    region = np.concatenate([[0] * mhc.shape[1]] + [[b + 1] * bsize for b in range(n_blocks)])

    off = mhc.shape[1]
    blk = rng.choice(n_blocks, 9, replace=False)
    pos = lambda b: off + b * bsize + rng.randint(3, bsize - 3)
    pairs = [(pos(blk[0]), pos(blk[1])), (pos(blk[2]), pos(blk[3]))]
    mains = [pos(b) for b in blk[4:9]]

    eta = hidden * H + 0.3 * sum(G[:, j] for j in mains)
    for a, b in pairs:
        eta = eta + epi * ((G[:, a] > 0) & (G[:, b] > 0))
    eta = eta - np.median(eta)
    y = (rng.rand(n) < 1 / (1 + np.exp(-eta))).astype(int)
    planted = [frozenset((region[a], region[b])) for a, b in pairs]
    return G, y, region, planted


# ------------------------------------------------------------ helpers
def binary_entropy(p):
    p = np.clip(p, 0, 1)
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p))


def single_ig(G, yf, hy):
    n, k = G.shape
    codes = (G.astype(int) + 3 * np.arange(k)).ravel()
    w = np.broadcast_to(yf[:, None], (n, k)).ravel()
    t = np.bincount(codes, minlength=3 * k).reshape(k, 3)
    p = np.bincount(codes, weights=w, minlength=3 * k).reshape(k, 3)
    return hy - np.sum(t / n * binary_entropy(p / np.maximum(t, 1)), 1)


def pair_tables(G, yf):
    """3x3 tot/pos counts for all pairs a<b (vectorised per row)."""
    n, k = G.shape
    Gi = G.astype(int)
    tots, poss = [], []
    for a in range(k - 1):
        m = k - a - 1
        c = (Gi[:, a][:, None] * 3 + Gi[:, a + 1:] + 9 * np.arange(m)[None, :]).ravel()
        w = np.broadcast_to(yf[:, None], (n, m)).ravel()
        tots.append(np.bincount(c, minlength=9 * m).reshape(m, 9))
        poss.append(np.bincount(c, weights=w, minlength=9 * m).reshape(m, 9))
    return np.vstack(tots).astype(float), np.vstack(poss)


def joint_ig(tot, pos, n, hy):
    return hy - np.sum(tot / n * binary_entropy(pos / np.maximum(tot, 1)), 1)


def lrt_interaction(tot, pos, n_iter=30):
    ga, gb = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)
    D = np.column_stack([np.ones(9), ga == 1, ga == 2, gb == 1, gb == 2]).astype(float)
    beta = np.zeros((tot.shape[0], 5))
    for _ in range(n_iter):
        mu = 1 / (1 + np.exp(-(beta @ D.T)))
        w = tot * mu * (1 - mu) + 1e-9
        H = np.einsum("pc,ci,cj->pij", w, D, D) + 1e-6 * np.eye(5)
        beta = beta + np.linalg.solve(H, ((pos - tot * mu) @ D)[..., None])[..., 0]
    mu = np.clip(1 / (1 + np.exp(-(beta @ D.T))), 1e-12, 1 - 1e-12)
    ll_add = np.sum(pos * np.log(mu) + (tot - pos) * np.log(1 - mu), 1)
    ps = pos / np.maximum(tot, 1)
    ll_sat = np.sum(xlogy(pos, ps) + xlogy(tot - pos, 1 - ps), 1)
    return np.maximum(2 * (ll_sat - ll_add), 0)


def bh(p):
    m = len(p); o = np.argsort(p)
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(q, 1)
    return out


def ld_groups(X, thr):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
    n, k = Z.shape
    c = (Z.T @ Z) / n
    i, j = np.where(np.triu(c * c > thr, 1))
    return connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(k, k)), directed=False)[1]


# ------------------------------------------------------------ methods
def run_methods(G, y, cand, ia, ib, valid, tot, pos, grp_cand, rng):
    """Each method returns (ranked list of pair indices, selected set or None)."""
    Gc = G[:, cand]
    n = len(y)
    yf = y.astype(float)
    hy = float(binary_entropy(yf.mean()))
    out = {}
    vidx = np.where(valid)[0]

    # M1: IG synergy + per-pair permutation on top-100 by synergy
    ig1 = single_ig(Gc, yf, hy)
    syn = joint_ig(tot, pos, n, hy) - ig1[ia] - ig1[ib] - 2.0 / n
    order = vidx[np.argsort(syn[vidx])[::-1]]
    top = order[:100]
    sel = []
    for p_ in top:
        a, b = ia[p_], ib[p_]
        code = (Gc[:, a] * 3 + Gc[:, b]).astype(int)
        t9 = np.bincount(code, minlength=9).astype(float)
        null = []
        for _ in range(100):
            yp = rng.permutation(yf)
            p9 = np.bincount(code, weights=yp, minlength=9)
            ig_ab = single_ig(Gc[:, [a, b]], yp, hy)
            null.append(joint_ig(t9[None], p9[None], n, hy)[0] - ig_ab.sum() - 2.0 / n)
        if (1 + np.sum(np.array(null) >= syn[p_])) / 101 < ALPHA:
            sel.append(p_)
    out["M1_IG_synergy_perm"] = (list(order), set(sel))

    # M2 / M3: main-effect-adjusted LRT, BH; M3 adds the LD-graph cis filter
    lrt = np.zeros(len(ia))
    lrt[vidx] = lrt_interaction(tot[vidx], pos[vidx])
    pv = stats.chi2.sf(lrt, 4)
    for name, mask in (("M2_LRT_noCisFilter", valid),
                       ("M3_LRT_LDgraph_PROPOSED", valid & (grp_cand[ia] != grp_cand[ib]))):
        idx = np.where(mask)[0]
        q = bh(pv[idx])
        ranked = idx[np.argsort(pv[idx])]
        out[name] = (list(ranked), set(idx[q < ALPHA]))

    # M4: tree split co-occurrence (parent -> child gain)
    gbm = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=0).fit(Gc, y)
    S = np.zeros((len(cand), len(cand)))
    for est in gbm.estimators_[:, 0]:
        t = est.tree_
        for node in range(t.node_count):
            f = t.feature[node]
            if f < 0:
                continue
            for ch in (t.children_left[node], t.children_right[node]):
                g = t.feature[ch]
                if g >= 0 and g != f:
                    l, r = t.children_left[ch], t.children_right[ch]
                    gain = (t.weighted_n_node_samples[ch] * t.impurity[ch]
                            - t.weighted_n_node_samples[l] * t.impurity[l]
                            - t.weighted_n_node_samples[r] * t.impurity[r])
                    S[min(f, g), max(f, g)] += max(gain, 0)
    sc = S[ia, ib]
    out["M4_Tree_cooccurrence"] = (list(np.argsort(sc)[::-1]), None)

    # M5: L1-logistic on main effects + all valid pairwise products
    P = Gc[:, ia[vidx]] * Gc[:, ib[vidx]]
    F = StandardScaler().fit_transform(np.hstack([Gc, P]))
    m = LogisticRegression(penalty="l1", solver="liblinear", C=0.05, max_iter=2000).fit(F, y)
    coef = np.abs(m.coef_[0][Gc.shape[1]:])
    full = np.zeros(len(ia)); full[vidx] = coef
    out["M5_L1_products"] = (list(np.argsort(full)[::-1]), set(vidx[coef > 0]))

    # M6: XGBoost SHAP interaction values
    if HAS_XGB:
        bst = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.5, eval_metric="logloss", verbosity=0).fit(Gc, y)
        rows = rng.choice(n, min(600, n), replace=False)
        I = bst.get_booster().predict(xgb.DMatrix(Gc[rows]), pred_interactions=True)
        M = np.abs(I[:, :-1, :-1]).mean(0)
        out["M6_XGB_SHAP_interaction"] = (list(np.argsort(M[ia, ib])[::-1]), None)
    return out


def score(ranked, selected, ia, ib, cand, region, planted):
    ra, rb = region[cand[ia]], region[cand[ib]]
    def is_true(p): return frozenset((ra[p], rb[p])) in planted and ra[p] != rb[p]
    def is_cis(p): return ra[p] == rb[p]
    topk = ranked[:TOPK]
    found_top = {frozenset((ra[p], rb[p])) for p in topk if is_true(p)}
    res = {"Top10_true": sum(is_true(p) for p in topk),
           "Top10_phantom_cis": sum(is_cis(p) for p in topk),
           "Recall_in_top10": len(found_top) / max(len(planted), 1) if planted else np.nan}
    if selected is not None:
        sel = list(selected)
        found = {frozenset((ra[p], rb[p])) for p in sel if is_true(p)}
        n_true = sum(is_true(p) for p in sel)
        res.update({"N_selected": len(sel), "N_sel_phantom_cis": sum(is_cis(p) for p in sel),
                    "FDR": (len(sel) - n_true) / len(sel) if sel else 0.0,
                    "Power": len(found) / len(planted) if planted else np.nan,
                    "AnyFalsePositive": int(len(sel) - n_true > 0)})
    return res


# ---------------------------------------------------------------- main
rows = []
T0 = time.time()
print("SIM-BENCH | reps=%d | n=%d | XGBoost=%s" % (REPS, N, HAS_XGB))
for sname, prm in SCENARIOS.items():
    for rep in range(REPS):
        rng = np.random.RandomState(1000 * (list(SCENARIOS).index(sname) + 1) + rep)
        G, y, region, planted = simulate(rng, prm["hidden"], prm["epi"])
        if prm["epi"] == 0:
            planted = []
        grp_all = ld_groups(G, LD_GROUP_R2)
        s, _ = chi2(G, y)
        cand = np.argsort(np.nan_to_num(s))[::-1][:N_CAND]
        Gc = G[:, cand]
        ia, ib = np.triu_indices(len(cand), 1)
        tot, pos = pair_tables(Gc, y.astype(float))
        r2 = np.corrcoef(Gc.T) ** 2
        valid = (tot >= MIN_CELL).all(1) & (np.nan_to_num(r2[ia, ib]) < LD_R2_MAX)
        cand_has_truth = np.mean([any(region[c] == r for c in cand) and True for pl in planted for r in pl]) if planted else np.nan

        res = run_methods(G, y, cand, ia, ib, valid, tot, pos, grp_all[cand], rng)
        for mname, (ranked, selected) in res.items():
            r = score(ranked, selected, ia, ib, cand, region, set(planted))
            r.update({"Scenario": sname, "Rep": rep + 1, "Method": mname,
                      "TruthRegionsInCandidates": cand_has_truth})
            rows.append(r)
        print("%s rep %d done (%.0fs total)" % (sname, rep + 1, time.time() - T0), flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "sim_bench_all_reps.csv"), index=False)

R = pd.DataFrame(rows)
cols = ["Top10_true", "Top10_phantom_cis", "Recall_in_top10", "N_selected",
        "N_sel_phantom_cis", "FDR", "Power", "AnyFalsePositive"]
S = R.groupby(["Scenario", "Method"])[[c for c in cols if c in R]].mean().round(3)
S.to_csv(os.path.join(OUT, "sim_bench_summary.csv"))
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print("\n", S)
print("\nAnyFalsePositive = family-wise error rate (fraction of reps with >=1 false pair).")
print("Total time %.1f min | outputs in %s" % ((time.time() - T0) / 60, OUT))
