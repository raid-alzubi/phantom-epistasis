"""High-level entry point: LD-aware, main-effect-adjusted pairwise interaction scan.

This wraps the functions in :mod:`phantomepi.epi_methods` in the order used in
the paper (method M3 / M3b): marginal chi-square ranking, LD-graph regions,
region-capped candidate selection, 3x3 genotype tables, cell and LD filters,
cis exclusion, likelihood-ratio test and Benjamini-Hochberg control.
"""
import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2

from . import epi_methods as em


def ld_aware_scan(X, y, snp_names=None, n_candidates=200, region_cap=20,
                  region_r2=0.05, test="4df", alpha=0.05, return_all=False):
    """Scan SNP pairs for interaction while excluding pairs within one LD region.

    Parameters
    ----------
    X : array (n_samples, n_snps), allele counts 0/1/2 (no missing values)
    y : array (n_samples,), 1 = case, 0 = control
    snp_names : optional list of SNP identifiers
    n_candidates : number of SNPs taken forward (ranked by marginal chi-square)
    region_cap : maximum candidates per LD-graph region (0 = no cap)
    region_r2 : r^2 threshold that defines LD-graph edges
    test : "4df" (saturated 3x3 vs genotypic main effects, M3) or
           "1df" (product term, M3b)
    alpha : Benjamini-Hochberg FDR level
    return_all : if True, return every tested pair; otherwise only selected pairs

    Returns
    -------
    pandas.DataFrame with SNP_A, SNP_B, region_A, region_B, p, q, selected
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    if np.isnan(X).any():
        raise ValueError("X contains missing values; impute first (the paper uses the per-SNP median).")
    names = np.asarray(snp_names if snp_names is not None else ["SNP%d" % j for j in range(X.shape[1])])

    groups = em.ld_groups(X, region_r2)
    s, _ = chi2(X, y)
    order = np.argsort(np.nan_to_num(s))[::-1]
    cand = em.select_candidates(order, groups, n_candidates, region_cap)
    Gc = X[:, cand]
    ia, ib, tot, pos, valid = em.prepare_pairs(Gc, y)
    g = groups[cand]
    trans = valid & (g[ia] != g[ib])

    idx = np.where(trans)[0]
    if test == "4df":
        p = em.lrt_4df(tot[idx], pos[idx])
    elif test == "1df":
        p = em.lrt_1df(tot[idx], pos[idx])
    else:
        raise ValueError("test must be '4df' or '1df'")
    q = em.bh(p)
    out = pd.DataFrame({
        "SNP_A": names[cand[ia[idx]]], "SNP_B": names[cand[ib[idx]]],
        "region_A": g[ia[idx]], "region_B": g[ib[idx]],
        "p": p, "q": q, "selected": q < alpha,
    }).sort_values("p", ignore_index=True)
    out.attrs.update({"n_candidates": len(cand), "n_pairs": len(ia), "n_valid": int(valid.sum()),
                      "n_tested_trans": len(idx), "n_regions": int(len(np.unique(groups)))})
    return out if return_all else out[out["selected"]].reset_index(drop=True)
