"""Individual-level interaction tests, conditioning helpers and pair filters.

Used by the revision analyses (scripts 11-14):

* ``load_genotypes`` / ``load_annotation``  - same loading rules as the paper scripts
* ``principal_components``                  - PCs from standardised genotypes
* ``stepwise_signals``                      - forward selection of conditional signals
                                              (vectorised score tests)
* ``pair_lrt_individual``                   - batched individual-level logistic LRT for
                                              SNP pairs with covariates (4-df or 1-df)
* ``pair_filters``                          - LD-graph, distance and trans-only exclusions
* ``main_effect_cells`` / ``bootstrap_pvalues`` - parametric bootstrap under the
                                              genotypic main-effects model (cell level)
* ``synergy_cells``                         - information-gain synergy from 3x3 cells
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from . import epi_methods as em


# ------------------------------------------------------------------ loading
NON_SNP_COLUMNS = {"Unnamed: 0", "sex", "Sex", "SEX", "IID", "FID", "ID", "id", "sample", "sample_id", "Sample"}


def load_sex(path):
    """Sex covariate from the analysis CSV, if it has a 'sex' column (1/2, M/F, male/female or 0/1).

    Returns a float array coded 1 = male, 0 = female (missing set to the mean), or None."""
    cols = pd.read_csv(path, nrows=0).columns
    col = next((c for c in ("sex", "Sex", "SEX") if c in cols), None)
    if col is None:
        return None
    s = pd.read_csv(path, usecols=[col])[col].astype(str).str.strip().str.lower()
    code = {"1": 1.0, "m": 1.0, "male": 1.0, "2": 0.0, "f": 0.0, "female": 0.0, "0": 0.0}
    v = s.map(code).astype(float).values
    if np.isnan(v).all():
        return None
    return np.where(np.isnan(v), np.nanmean(v), v)


def load_genotypes(path, max_missing=0.2, min_maf=0.01):
    """Read the analysis CSV (SNP columns + 'y'); median-impute; MAF/missingness filter."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c in NON_SNP_COLUMNS])
    y = pd.to_numeric(df.pop("y")).values.astype(int)
    X = df.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    miss = np.isnan(X).mean(0)
    X = np.where(np.isnan(X), np.nanmedian(X, 0), X)
    maf = np.minimum(X.mean(0) / 2, 1 - X.mean(0) / 2)
    keep = (miss <= max_missing) & (maf >= min_maf) & (X.std(0) > 0)
    X = np.clip(np.rint(X[:, keep]), 0, 2).astype(np.float32)
    return X, y, np.array(df.columns)[keep]


def load_annotation(path, names):
    ann = pd.read_csv(path, dtype={"CHR": str}).drop_duplicates("SNP").set_index("SNP").reindex(names)
    chrom = ann["CHR"].fillna("NA").astype(str).str.replace("chr", "", regex=False).values
    pos = pd.to_numeric(ann["POS"], errors="coerce").fillna(-1e12).values
    return chrom, pos


def mhc_mask(chrom, pos, start=25e6, end=34e6):
    return (chrom == "6") & (pos >= start) & (pos <= end)


def principal_components(X, k=10, mask=None):
    Z = X if mask is None else X[:, mask]
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    return U[:, :k] * S[:k] / np.sqrt(len(Z))


# ------------------------------------------------------------------ logistic fits
def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logit(D, y, n_iter=50, ridge=1e-6):
    """Plain IRLS; returns (beta, mu, loglik)."""
    beta = np.zeros(D.shape[1])
    m = y.mean()
    beta[0] = np.log(m / (1 - m))
    for _ in range(n_iter):
        mu = _sigmoid(D @ beta)
        w = mu * (1 - mu) + 1e-9
        H = D.T @ (D * w[:, None]) + ridge * np.eye(D.shape[1])
        step = np.linalg.solve(H, D.T @ (y - mu))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    mu = np.clip(_sigmoid(D @ beta), 1e-12, 1 - 1e-12)
    return beta, mu, float(np.sum(xlogy(y, mu) + xlogy(1 - y, 1 - mu)))


def stepwise_signals(Xc, y, base, threshold, max_steps=10):
    """Forward selection of columns of Xc by vectorised score tests.

    base: n x c design (must contain an intercept column). Returns list of
    (column index, score-test p-value at entry).
    """
    D = base.astype(float)
    Xc = Xc.astype(float)
    chosen = []
    for _ in range(max_steps):
        _, mu, _ = fit_logit(D, y)
        w = mu * (1 - mu)
        U = Xc.T @ (y - mu)
        WD = D * w[:, None]
        M = np.linalg.pinv(D.T @ WD)
        A = Xc.T @ WD
        V = (Xc ** 2 * w[:, None]).sum(0) - np.einsum("pc,cd,pd->p", A, M, A)
        chi = np.where(V > 1e-8, U ** 2 / np.maximum(V, 1e-8), 0.0)
        if chosen:
            chi[[c for c, _ in chosen]] = 0
        j = int(np.argmax(chi))
        p = float(stats.chi2.sf(chi[j], 1))
        if p >= threshold:
            break
        chosen.append((j, p))
        D = np.column_stack([D, Xc[:, j]])
    return chosen


def _loglik(Xb, beta, y):
    mu = np.clip(_sigmoid(np.matmul(Xb, beta[..., None])[..., 0]), 1e-12, 1 - 1e-12)
    return np.sum(xlogy(y[None, :], mu) + xlogy(1 - y[None, :], 1 - mu), 1), mu


def _batched_logit(Xb, y, beta0=None, n_iter=60, ridge=1e-4, tol=1e-7):
    """Damped IRLS (step halving) for a batch of designs Xb (B x n x k) with a shared outcome.

    The log-likelihood never decreases between iterations, so a full model started at the
    null estimate always has loglik >= null loglik. Returns (loglik (B,), beta, converged (B,))."""
    B, n, k = Xb.shape
    if beta0 is None:
        beta = np.zeros((B, k))
        m = y.mean()
        beta[:, 0] = np.log(m / (1 - m))
    else:
        beta = beta0.copy()
    I = ridge * np.eye(k)
    Xt = Xb.transpose(0, 2, 1)
    ll, mu = _loglik(Xb, beta, y)
    conv = np.zeros(B, bool)
    for _ in range(n_iter):
        w = mu * (1 - mu) + 1e-9
        H = np.matmul(Xt * w[:, None, :], Xb) + I
        g = np.matmul(Xt, (y[None, :] - mu)[..., None])[..., 0] - ridge * beta
        step = np.linalg.solve(H, g[..., None])[..., 0]
        t = np.ones(B)
        for _h in range(12):                                  # step halving where loglik drops
            cand = beta + t[:, None] * step
            ll_new, mu_new = _loglik(Xb, cand, y)
            bad = ll_new < ll - 1e-10
            if not bad.any():
                break
            t[bad] *= 0.5
        ok = ~bad
        beta[ok] = cand[ok]
        conv = np.abs(ll_new - ll) < tol
        ll[ok], mu[ok] = ll_new[ok], mu_new[ok]
        if conv.all():
            break
    return ll, beta, conv


def pair_lrt_individual(G, ia, ib, y, covars=None, test="4df", batch=64):
    """Individual-level LRT for interaction between SNP pairs, adjusted for covariates.

    Null model: intercept + covariates + genotypic main effects of A and B (2 indicators each).
    4df: adds the 4 products of the indicators (saturated in the two genotypes).
    1df: adds the product of allele counts g_A * g_B.
    Returns p-values (one per pair).
    """
    n = len(y)
    y = y.astype(float)
    base = np.ones((n, 1)) if covars is None else np.column_stack([np.ones(n), covars])
    G = G.astype(float)
    H1, H2 = (G == 1).astype(float), (G == 2).astype(float)
    p = np.ones(len(ia))
    for s in range(0, len(ia), batch):
        a, b = ia[s:s + batch], ib[s:s + batch]
        Bn = len(a)
        main = np.stack([H1[:, a].T, H2[:, a].T, H1[:, b].T, H2[:, b].T], axis=2)    # B x n x 4
        X0 = np.concatenate([np.broadcast_to(base, (Bn,) + base.shape), main], axis=2)
        if test == "4df":
            inter = np.stack([main[..., 0] * main[..., 2], main[..., 0] * main[..., 3],
                              main[..., 1] * main[..., 2], main[..., 1] * main[..., 3]], axis=2)
            df = 4
        else:
            inter = (G[:, a].T * G[:, b].T)[..., None]
            df = 1
        X1 = np.concatenate([X0, inter], axis=2)
        ll0, b0, _ = _batched_logit(X0, y)
        start = np.concatenate([b0, np.zeros((Bn, X1.shape[2] - X0.shape[2]))], axis=1)
        ll1, _, _ = _batched_logit(X1, y, beta0=start)
        p[s:s + batch] = stats.chi2.sf(np.maximum(2 * (ll1 - ll0), 0), df)
    return p


# ------------------------------------------------------------------ pair filters
def pair_filters(cand, ia, ib, chrom, pos, groups, windows=(1e6, 5e6, 10e6)):
    """Boolean masks of pairs to KEEP under each exclusion rule."""
    c, q = chrom[cand], pos[cand]
    same_chr = (c[ia] == c[ib]) & (c[ia] != "NA")
    dist = np.abs(q[ia] - q[ib])
    out = {"none": np.ones(len(ia), bool),
           "ldgraph": groups[cand][ia] != groups[cand][ib],
           "trans_only": ~same_chr}
    for w in windows:
        out["dist_%dMb" % int(w / 1e6)] = ~(same_chr & (dist < w))
    return out


# ------------------------------------------------------------------ cell-level helpers
def main_effect_cells(tot, pos, n_iter=30):
    """Fitted cell probabilities under the genotypic main-effects model (pairs x 9)."""
    D = em.D_MAIN
    k = D.shape[1]
    beta = np.zeros((tot.shape[0], k))
    for _ in range(n_iter):
        mu = _sigmoid(beta @ D.T)
        w = tot * mu * (1 - mu) + 1e-9
        H = np.einsum("pc,ci,cj->pij", w, D, D) + 1e-6 * np.eye(k)
        beta = beta + np.linalg.solve(H, ((pos - tot * mu) @ D)[..., None])[..., 0]
    return np.clip(_sigmoid(beta @ D.T), 1e-9, 1 - 1e-9)


def lrt4_stat(tot, pos):
    ll_add = em.irls_cells(tot, pos, em.D_MAIN)
    ps = pos / np.maximum(tot, 1)
    ll_sat = np.sum(xlogy(pos, ps) + xlogy(tot - pos, 1 - ps), 1)
    return np.maximum(2 * (ll_sat - ll_add), 0)


def synergy_cells(tot, pos):
    """IG(A,B) - IG(A) - IG(B) from 3x3 cell counts (rows: pairs)."""
    n = tot.sum(1)
    cases = pos.sum(1)
    hy = em.binary_entropy(cases / n)

    def ig(t, p):
        return hy - np.sum(t / n[:, None] * em.binary_entropy(p / np.maximum(t, 1)), 1)

    ta, pa = tot.reshape(-1, 3, 3).sum(2), pos.reshape(-1, 3, 3).sum(2)
    tb, pb = tot.reshape(-1, 3, 3).sum(1), pos.reshape(-1, 3, 3).sum(1)
    return ig(tot, pos) - ig(ta, pa) - ig(tb, pb)


def bootstrap_pvalues(tot, pos, stat="lrt4", B=1000, rng=None):
    """Parametric bootstrap under the main-effects model, simulated at the cell level.

    Cell case counts are drawn as Binomial(cell size, fitted main-effects probability);
    this conditions on the genotype table, as the asymptotic test does.
    """
    rng = np.random.default_rng() if rng is None else rng
    f = lrt4_stat if stat == "lrt4" else synergy_cells
    obs = f(tot, pos)
    mu = main_effect_cells(tot, pos)
    exceed = np.zeros(len(tot))
    T = tot.astype(np.int64)
    for _ in range(B):
        sim = rng.binomial(T, mu).astype(float)
        exceed += f(tot, sim) >= obs - 1e-12
    return (1 + exceed) / (B + 1)


def clopper_pearson(k, n, alpha=0.05):
    lo = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def bootstrap_z_pvalues(tot, pos, stat="synergy", B=200, rng=None):
    """p-values from a parametric bootstrap under the main-effects model (cell level).

    The bootstrap mean m and variance v of each pair's statistic are matched to a scaled
    chi-square a*chi2_k (a = v / 2m, k = 2m^2 / v), which gives continuous p-values with
    modest B (both statistics are non-negative and right-skewed), so BH can be applied
    across many pairs."""
    rng = np.random.default_rng() if rng is None else rng
    f = lrt4_stat if stat == "lrt4" else synergy_cells
    obs = f(tot, pos)
    mu = main_effect_cells(tot, pos)
    T = tot.astype(np.int64)
    s1 = np.zeros(len(tot)); s2 = np.zeros(len(tot))
    for _ in range(B):
        v = f(tot, rng.binomial(T, mu).astype(float))
        s1 += v; s2 += v * v
    m = np.maximum(s1 / B, 1e-12)
    var = np.maximum(s2 / B - m * m, 1e-24)
    a, k = var / (2 * m), 2 * m * m / var
    return stats.chi2.sf(np.maximum(obs, 0) / a, k)


def tail_pvalue(tot1, pos1, stat="lrt4", B=100000, rng=None, chunk=20000):
    """Tail-accurate parametric-bootstrap p-value for ONE pair (9 cells), vectorised over draws.

    Case counts are redrawn B times as Binomial(cell size, fitted main-effects probability);
    returns (p, exceedances, B) with p = (1 + exceedances) / (B + 1), resolution about 1/B."""
    rng = np.random.default_rng() if rng is None else rng
    tot1 = np.asarray(tot1, float).reshape(1, 9); pos1 = np.asarray(pos1, float).reshape(1, 9)
    if stat == "lrt4":
        f = lrt4_stat
    else:
        f = lambda T, P: stats.chi2.isf(np.clip(em.lrt_1df(T, P), 1e-300, 1), 1)
    obs = float(f(tot1, pos1)[0])
    mu = main_effect_cells(tot1, pos1)[0]
    T = tot1[0].astype(np.int64)
    exceed, done = 0, 0
    while done < B:
        c = min(chunk, B - done)
        sim = rng.binomial(np.broadcast_to(T, (c, 9)), np.broadcast_to(mu, (c, 9))).astype(float)
        exceed += int((f(np.broadcast_to(tot1[0], (c, 9)).copy(), sim) >= obs - 1e-9).sum())
        done += c
    return (1 + exceed) / (B + 1), exceed, B
