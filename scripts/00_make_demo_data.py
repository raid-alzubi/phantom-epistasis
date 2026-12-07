# ================================================================
# 00_make_demo_data.py : small synthetic dataset to try the package
#
# The WTCCC genotypes used in the paper are under controlled access. This script
# writes a synthetic case-control dataset with the same file format:
#   * 22 chromosomes of SNPs simulated as Markov chains of haplotypes (local LD)
#   * a long "MHC-like" block on chromosome 6 (25-34 Mb) with strong long-range LD
#   * an untyped high-effect variant in that block (removed from the output), which
#     creates phantom epistasis between MHC SNPs
#   * one true inter-chromosomal interaction (joint carriage) between two SNPs
#
# Output: data/demo_genotypes.csv (SNP columns + y), data/demo_annotation.csv
#   python scripts/00_make_demo_data.py
# ================================================================
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
N, SNPS_PER_CHR, MHC_SNPS = 3000, 60, 150
os.makedirs("data", exist_ok=True)


def chain(n_hap, m, stay, rng):
    """Haplotypes along a chromosome: each SNP copies the previous one with prob. `stay`."""
    H = np.zeros((n_hap, m), dtype=np.int8)
    f = rng.uniform(0.1, 0.5, m)
    H[:, 0] = rng.random(n_hap) < f[0]
    for j in range(1, m):
        new = rng.random(n_hap) < f[j]
        H[:, j] = np.where(rng.random(n_hap) < stay, H[:, j - 1], new)
    return H


cols, chrom, pos = [], [], []
G = []
for c in range(1, 23):
    m = MHC_SNPS if c == 6 else SNPS_PER_CHR
    H = chain(2 * N, m, 0.9 if c == 6 else 0.5, rng)
    if c == 6:   # untyped variant = a haplotype of two MHC SNPs, so every typed SNP tags it imperfectly
        hap = (H[:, 70] & H[:, 80]).astype(bool)
        carrier = (hap[:N] | hap[N:]).astype(float)
    G.append(H[:N] + H[N:])
    for j in range(m):
        cols.append("snp%d_%d" % (c, j)); chrom.append(str(c))
        pos.append(int(25e6 + j * 6e4) if c == 6 else int(1e6 + j * 2e6))
G = np.hstack(G).astype(float)
names = np.array(cols)
mhc = np.where(np.array(chrom) == "6")[0]
hidden = mhc[[70, 80]]                                # SNPs defining the untyped haplotype
a, b = np.where(np.array(chrom) == "2")[0][10], np.where(np.array(chrom) == "11")[0][20]
eta = 3.0 * carrier + 2.0 * ((G[:, a] > 0) & (G[:, b] > 0))
eta = eta - eta.mean()
y = (rng.random(N) < 1 / (1 + np.exp(-eta))).astype(int)
keep = np.ones(len(names), bool); keep[hidden] = False
df = pd.DataFrame(G[:, keep].astype(int), columns=names[keep]); df["y"] = y
df.to_csv("data/demo_genotypes.csv", index=False)
pd.DataFrame({"SNP": names[keep], "CHR": np.array(chrom)[keep], "POS": np.array(pos)[keep], "GENES": ""}).to_csv(
    "data/demo_annotation.csv", index=False)
print("demo data: %d samples (%d cases), %d SNPs; true interaction %s x %s; untyped variant removed"
      % (N, y.sum(), keep.sum(), names[a], names[b]))
