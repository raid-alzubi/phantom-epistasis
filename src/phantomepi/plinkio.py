"""Minimal PLINK 1 binary I/O and wrappers for PLINK 1.9 epistasis scans.

Used for the exhaustive (screening-free) inter-chromosomal scan and for the
concordance check of our 4-df / 1-df tests against PLINK. Requires the PLINK 1.9
binary (https://www.cog-genomics.org/plink/1.9/); pass its path.
"""
import os
import subprocess

import numpy as np
import pandas as pd
from scipy import stats

_CODE = np.array([0b00, 0b10, 0b11], dtype=np.uint8)   # dosage 0/1/2 -> PLINK 2-bit code


def write_bed(G, prefix, names, chrom, pos, y=None):
    """Write G (n x p, values 0/1/2) as prefix.bed/.bim/.fam (SNP-major)."""
    G = np.asarray(G, dtype=np.int64)
    n, p = G.shape
    # PLINK needs each chromosome in one contiguous block: sort by chromosome, then position
    ch_code = np.array([int(c_) if str(c_).isdigit() else (23 if str(c_) in ("X", "23") else 0) for c_ in chrom])
    order = np.lexsort((np.asarray(pos, float), ch_code))
    G, names = G[:, order], np.asarray(names)[order]
    chrom, pos = np.asarray(chrom, dtype=object)[order], np.asarray(pos, float)[order]
    npad = (n + 3) // 4 * 4
    codes = np.zeros((p, npad), dtype=np.uint8)
    codes[:, :n] = _CODE[np.clip(G, 0, 2)].T
    c = codes.reshape(p, npad // 4, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    with open(prefix + ".bed", "wb") as f:
        f.write(bytes([0x6C, 0x1B, 0x01]))
        f.write(packed.tobytes())
    ch = [str(c_) if str(c_) not in ("NA", "nan") else "0" for c_ in chrom]
    bp = [int(max(q, 1)) if q > 0 else 0 for q in pos]
    pd.DataFrame({"c": ch, "s": names, "g": 0, "b": bp, "a1": "A", "a2": "B"}).to_csv(
        prefix + ".bim", sep="\t", header=False, index=False)
    ph = (np.asarray(y) + 1) if y is not None else np.full(n, -9)
    pd.DataFrame({"f": ["F%d" % i for i in range(n)], "i": ["I%d" % i for i in range(n)], "p": 0, "m": 0,
                  "s": 0, "y": ph}).to_csv(prefix + ".fam", sep=" ", header=False, index=False)


def write_pheno(y, path):
    n = len(y)
    pd.DataFrame({"f": ["F%d" % i for i in range(n)], "i": ["I%d" % i for i in range(n)],
                  "y": np.asarray(y) + 1}).to_csv(path, sep=" ", header=False, index=False)


def read_epi(path, df_default=4):
    E = pd.read_csv(path, sep=r"\s+")
    E.columns = [c.upper() for c in E.columns]
    if "P" not in E.columns and "STAT" in E.columns:
        E["P"] = stats.chi2.sf(E["STAT"].astype(float), df_default)
    return E


def run_epistasis(plink, bfile, out, test="boost", pheno=None, exclude=None, extract=None,
                  epi1=1e-4, threads=1, extra=()):
    """Run PLINK --fast-epistasis boost (test='boost') or --epistasis (test='logistic').

    Returns the reported pairs (p <= epi1) as a DataFrame with columns SNP1, SNP2, P."""
    flags = ["--fast-epistasis", "boost"] if test == "boost" else ["--epistasis"]
    cmd = [plink, "--bfile", bfile, "--allow-no-sex", "--out", out, "--threads", str(threads),
           "--epi1", "%g" % epi1] + flags + list(extra)
    if pheno:
        cmd += ["--pheno", pheno]
    if exclude:
        cmd += ["--exclude", exclude]
    if extract:
        cmd += ["--extract", extract]
    r = subprocess.run(cmd, capture_output=True, text=True)
    f = out + ".epi.cc"
    if r.returncode != 0 or not os.path.exists(f):
        raise RuntimeError("PLINK failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    return read_epi(f, 4 if test == "boost" else 1)


def n_trans_pairs(chrom):
    """Number of pairs on different (known) chromosomes."""
    c = pd.Series([x for x in chrom if str(x) not in ("NA", "0", "nan")]).value_counts().values.astype(float)
    tot = c.sum()
    return int((tot * tot - (c * c).sum()) / 2)


def exclude_pairs(E, chrom, pos, rule="trans_only", window_bp=5e6, groups=None):
    """Apply a cis-exclusion rule to a table of SNP pairs (e.g. PLINK BOOST output).

    E: DataFrame with columns SNP1, SNP2 (and P). chrom, pos: dicts SNP -> chromosome / bp.
    rule: 'trans_only' (drop same-chromosome pairs), 'distance' (drop same-chromosome pairs
    closer than window_bp) or 'ldgraph' (drop pairs in the same region; groups: dict SNP -> region).
    Returns the rows that survive the rule."""
    c1 = E["SNP1"].map(chrom); c2 = E["SNP2"].map(chrom)
    same = (c1 == c2) & c1.notna()
    if rule == "trans_only":
        keep = ~same
    elif rule == "distance":
        d = (E["SNP1"].map(pos) - E["SNP2"].map(pos)).abs()
        keep = ~(same & (d < window_bp))
    elif rule == "ldgraph":
        if groups is None:
            raise ValueError("groups is required for the ldgraph rule")
        keep = E["SNP1"].map(groups) != E["SNP2"].map(groups)
    else:
        raise ValueError("unknown rule: %s" % rule)
    return E[keep.values]
