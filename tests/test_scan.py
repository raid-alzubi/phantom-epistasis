import numpy as np
import pytest

from phantomepi import ld_aware_scan, epi_methods as em


def _sim(n=1500, m=60, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.binomial(2, 0.3, size=(n, m)).astype(np.float32)
    return X, rng


def test_bh_monotone_and_bounded():
    p = np.array([0.01, 0.04, 0.03, 0.5])
    q = em.bh(p)
    assert np.all(q >= p) and np.all(q <= 1)
    assert q[np.argsort(p)].tolist() == sorted(q.tolist())


def test_null_scan_selects_nothing():
    X, rng = _sim()
    y = rng.binomial(1, 0.5, X.shape[0])
    res = ld_aware_scan(X, y, n_candidates=30, region_cap=0, return_all=True)
    assert len(res) > 0
    assert res["selected"].sum() == 0


def test_planted_interaction_is_found():
    X, rng = _sim(n=3000, seed=1)
    a, b = (X[:, 3] > 0), (X[:, 7] > 0)
    logit = -0.5 + 1.5 * (a & b)
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    res = ld_aware_scan(X, y, n_candidates=20, region_cap=0)
    pairs = {frozenset(t) for t in zip(res["SNP_A"], res["SNP_B"])}
    assert frozenset({"SNP3", "SNP7"}) in pairs


def test_pairs_in_one_ld_region_are_excluded():
    X, rng = _sim(seed=2)
    X[:, 1] = X[:, 0]                       # perfect LD: one region
    y = rng.binomial(1, 0.5, X.shape[0])
    res = ld_aware_scan(X, y, n_candidates=30, region_cap=0, return_all=True)
    assert not (res["region_A"] == res["region_B"]).any()


def test_missing_values_rejected():
    X, rng = _sim()
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        ld_aware_scan(X, rng.binomial(1, 0.5, X.shape[0]))


def test_individual_matches_cell_level_without_covariates():
    from phantomepi import indiv as iv
    X, rng = _sim(n=1500, m=12, seed=4)
    y = rng.binomial(1, 0.5, X.shape[0])
    ia, ib, tot, pos, valid = em.prepare_pairs(X, y)
    k = np.where(valid)[0][:15]
    p_cell = em.lrt_4df(tot[k], pos[k])
    p_ind = iv.pair_lrt_individual(X, ia[k], ib[k], y, None, "4df")
    assert np.allclose(np.log10(p_cell), np.log10(p_ind), atol=1e-4)


def test_bootstrap_null_is_calibrated():
    from phantomepi import indiv as iv
    X, rng = _sim(n=1500, m=30, seed=5)
    y = rng.binomial(1, 0.5, X.shape[0])
    ia, ib, tot, pos, valid = em.prepare_pairs(X, y)
    k = np.where(valid)[0]
    pz = iv.bootstrap_z_pvalues(tot[k], pos[k], "synergy", 150, np.random.default_rng(0))
    assert 0.01 < (pz < 0.05).mean() < 0.12
