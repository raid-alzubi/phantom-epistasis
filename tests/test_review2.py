import numpy as np

from phantomepi import indiv as iv
from phantomepi import plinkio as pk


def test_bed_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    G = rng.integers(0, 3, (9, 6))
    pre = str(tmp_path / "t")
    pk.write_bed(G, pre, ["s%d" % i for i in range(6)], ["1", "1", "2", "3", "NA", "4"], [1, 2, 3, 4, -1, 5])
    b = np.fromfile(pre + ".bed", np.uint8)
    assert list(b[:3]) == [0x6C, 0x1B, 0x01]
    d = b[3:].reshape(6, -1)
    dec = {0: 0, 2: 1, 3: 2}
    out = np.array([[dec[(d[j, i // 4] >> (2 * (i % 4))) & 3] for i in range(9)] for j in range(6)]).T
    assert (out == G[:, [4, 0, 1, 2, 3, 5]]).all()   # sorted: unknown chromosome first, then 1-4
    assert pk.n_trans_pairs(["1", "1", "2", "3", "NA", "4"]) == 9


def test_tail_pvalue_null_is_not_small():
    rng = np.random.default_rng(3)
    tot = np.full(9, 60.0)
    mu = iv.main_effect_cells(tot[None], (tot * 0.5)[None])[0]
    pos = rng.binomial(tot.astype(int), mu).astype(float)
    p, ex, B = iv.tail_pvalue(tot, pos, "lrt4", 4000, np.random.default_rng(0))
    assert 0.001 < p <= 1 and B == 4000


def test_exclude_pairs():
    import pandas as pd
    E = pd.DataFrame({"SNP1": ["a", "a", "b"], "SNP2": ["b", "c", "c"], "P": [1e-9, 1e-8, 1e-7]})
    chrom = {"a": "6", "b": "6", "c": "1"}; pos = {"a": 30e6, "b": 33e6, "c": 1e6}
    assert list(pk.exclude_pairs(E, chrom, pos, "trans_only").SNP2) == ["c", "c"]
    assert len(pk.exclude_pairs(E, chrom, pos, "distance", 1e6)) == 3
    assert len(pk.exclude_pairs(E, chrom, pos, "distance", 5e6)) == 2
    assert len(pk.exclude_pairs(E, chrom, pos, "ldgraph", groups={"a": 1, "b": 1, "c": 2})) == 2
