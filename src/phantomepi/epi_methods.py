# ================================================================
# epi_methods.py : shared pairwise-interaction detection methods
#
#   M1  IG synergy + per-pair label permutation   (information theory)
#   M2  4-df saturated LRT adjusted for genotypic main effects + BH
#   M3  M2 + LD-graph cis filter                   (evaluated pipeline, 4-df)
#   M3b 1-df product-term LRT (genotypic mains + gA*gB) + LD-graph filter
#                                                  (evaluated pipeline, 1-df)
#   M4  GBM parent->child split co-occurrence      (tree-based, xgbfi-like)
#   M5  L1-logistic on main effects + all pairwise products
#   M6  XGBoost SHAP interaction values            (needs xgboost)
#
# Every method returns (ranked pair indices, selected set or None).
# Pairs are indexed by (ia, ib) = np.triu_indices(n_candidates, 1).
# ================================================================

import numpy as np
from scipy import stats
from scipy.special import xlogy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

ALPHA = 0.05
MIN_CELL = 3
LD_R2_MAX = 0.5


# ---------------------------------------------------------------- utils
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


_GA, _GB = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)
D_MAIN = np.column_stack([np.ones(9), _GA == 1, _GA == 2, _GB == 1, _GB == 2]).astype(float)
D_PROD = np.column_stack([D_MAIN, _GA * _GB]).astype(float)


def irls_cells(tot, pos, D, n_iter=30):
    """Logistic fit on aggregated 3x3 cells for many pairs at once -> log-lik."""
    k = D.shape[1]
    beta = np.zeros((tot.shape[0], k))
    for _ in range(n_iter):
        mu = 1 / (1 + np.exp(-np.clip(beta @ D.T, -30, 30)))
        w = tot * mu * (1 - mu) + 1e-9
        H = np.einsum("pc,ci,cj->pij", w, D, D) + 1e-6 * np.eye(k)
        beta = beta + np.linalg.solve(H, ((pos - tot * mu) @ D)[..., None])[..., 0]
    mu = np.clip(1 / (1 + np.exp(-np.clip(beta @ D.T, -30, 30))), 1e-12, 1 - 1e-12)
    return np.sum(pos * np.log(mu) + (tot - pos) * np.log(1 - mu), 1)


def lrt_4df(tot, pos):
    ll_add = irls_cells(tot, pos, D_MAIN)
    ps = pos / np.maximum(tot, 1)
    ll_sat = np.sum(xlogy(pos, ps) + xlogy(tot - pos, 1 - ps), 1)
    return stats.chi2.sf(np.maximum(2 * (ll_sat - ll_add), 0), 4)


def lrt_1df(tot, pos):
    ll0 = irls_cells(tot, pos, D_MAIN)
    ll1 = irls_cells(tot, pos, D_PROD)
    return stats.chi2.sf(np.maximum(2 * (ll1 - ll0), 0), 1)


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return p
    o = np.argsort(p)
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1)
    return out


def ld_groups(X, thr, block=1000):
    """Connected components of {r^2 > thr} over all SNPs (genotypes only)."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
    n, k = Z.shape
    r, c = [], []
    for s in range(0, k, block):
        cc = (Z[:, s:s + block].T @ Z) / n
        i, j = np.where(cc * cc > thr)
        m = i + s < j
        r.append(i[m] + s)
        c.append(j[m])
    r, c = np.concatenate(r), np.concatenate(c)
    return connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(k, k)), directed=False)[1]


def select_candidates(order, groups, n_cand, cap=0):
    """Top-n_cand by a ranking; if cap>0, at most `cap` SNPs per LD-graph region."""
    if cap <= 0:
        return np.asarray(order[:n_cand])
    cnt, sel = {}, []
    for j in order:
        g = groups[j]
        if cnt.get(g, 0) < cap:
            sel.append(j)
            cnt[g] = cnt.get(g, 0) + 1
            if len(sel) == n_cand:
                break
    return np.array(sel)


def prepare_pairs(Gc, y):
    """Pair index arrays, 3x3 tables and the basic validity mask."""
    ia, ib = np.triu_indices(Gc.shape[1], 1)
    tot, pos = pair_tables(Gc, y.astype(float))
    r2 = np.nan_to_num(np.corrcoef(Gc.T) ** 2)
    valid = (tot >= MIN_CELL).all(1) & (r2[ia, ib] < LD_R2_MAX)
    return ia, ib, tot, pos, valid


# -------------------------------------------------------------- methods
def m1_ig_perm(Gc, y, ia, ib, valid, tot, pos, rng, n_top=100, n_perm=100):
    n = len(y)
    yf = y.astype(float)
    hy = float(binary_entropy(yf.mean()))
    ig1 = single_ig(Gc, yf, hy)
    syn = joint_ig(tot, pos, n, hy) - ig1[ia] - ig1[ib] - 2.0 / n
    vidx = np.where(valid)[0]
    order = vidx[np.argsort(syn[vidx])[::-1]]
    sel = []
    for p_ in order[:n_top]:
        a, b = ia[p_], ib[p_]
        code = (Gc[:, a] * 3 + Gc[:, b]).astype(int)
        t9 = np.bincount(code, minlength=9).astype(float)
        null = np.empty(n_perm)
        for k in range(n_perm):
            yp = rng.permutation(yf)
            p9 = np.bincount(code, weights=yp, minlength=9)
            null[k] = joint_ig(t9[None], p9[None], n, hy)[0] - single_ig(Gc[:, [a, b]], yp, hy).sum() - 2.0 / n
        if (1 + np.sum(null >= syn[p_])) / (n_perm + 1) < ALPHA:
            sel.append(p_)
    return list(order), set(sel)


def lrt_method(pv, mask):
    idx = np.where(mask)[0]
    q = bh(pv[idx])
    return list(idx[np.argsort(pv[idx])]), set(idx[q < ALPHA])


def m4_tree(Gc, y, ia, ib, seed=0):
    gbm = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=seed).fit(Gc, y)
    k = Gc.shape[1]
    S = np.zeros((k, k))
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
    return list(np.argsort(S[ia, ib])[::-1]), None


def m5_l1(Gc, y, ia, ib, valid):
    vidx = np.where(valid)[0]
    P = Gc[:, ia[vidx]] * Gc[:, ib[vidx]]
    F = StandardScaler().fit_transform(np.hstack([Gc, P]).astype(np.float32))
    m = LogisticRegression(penalty="l1", solver="liblinear", C=0.05, max_iter=2000).fit(F, y)
    coef = np.abs(m.coef_[0][Gc.shape[1]:])
    full = np.zeros(len(ia))
    full[vidx] = coef
    return list(np.argsort(full)[::-1]), set(vidx[coef > 0])


def m6_shap(Gc, y, ia, ib, rng, n_rows=600):
    bst = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.5, eval_metric="logloss", verbosity=0).fit(Gc, y)
    rows = rng.choice(len(y), min(n_rows, len(y)), replace=False)
    I = bst.get_booster().predict(xgb.DMatrix(Gc[rows]), pred_interactions=True)
    M = np.abs(I[:, :-1, :-1]).mean(0)
    return list(np.argsort(M[ia, ib])[::-1]), None


def run_all(Gc, y, ia, ib, valid, tot, pos, groups, rng, which="all"):
    """
    groups : dict {label: LD-group id per candidate SNP}; the first entry is
             the default used by M3/M3b. Extra entries add M3/M3b variants
             (e.g. different r^2 thresholds for sensitivity analysis).
    which  : "all" or "fast" (M2/M3/M3b only).
    """
    out = {}
    p4 = np.ones(len(ia))
    p1 = np.ones(len(ia))
    vidx = np.where(valid)[0]
    p4[vidx] = lrt_4df(tot[vidx], pos[vidx])
    p1[vidx] = lrt_1df(tot[vidx], pos[vidx])
    out["M2_LRT4df_noCisFilter"] = lrt_method(p4, valid)
    for j, (lab, g) in enumerate(groups.items()):
        trans = valid & (g[ia] != g[ib])
        suffix = "" if j == 0 else "_" + lab
        out["M3_LRT4df_LDgraph" + suffix] = lrt_method(p4, trans)
        out["M3b_LRT1df_LDgraph" + suffix] = lrt_method(p1, trans)
    if which == "all":
        out["M1_IG_synergy_perm"] = m1_ig_perm(Gc, y, ia, ib, valid, tot, pos, rng)
        out["M4_Tree_cooccurrence"] = m4_tree(Gc, y, ia, ib)
        out["M5_L1_products"] = m5_l1(Gc, y, ia, ib, valid)
        if HAS_XGB:
            out["M6_XGB_SHAP_interaction"] = m6_shap(Gc, y, ia, ib, rng)
    return out
