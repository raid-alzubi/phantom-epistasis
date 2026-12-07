# ================================================================
# demo.py : phantom epistasis on synthetic data in under a minute
#
#   python scripts/00_make_demo_data.py   # writes data/demo_*.csv
#   python scripts/demo.py
#
# Compares the standard 4-df interaction test without exclusion with the
# LD-aware scan (same test, same-region pairs excluded) on the demo data, which
# contain an untyped high-effect MHC-like haplotype and one true interaction.
# ================================================================
import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2

from phantomepi import ld_aware_scan
from phantomepi import epi_methods as em

d = pd.read_csv("data/demo_genotypes.csv")
y = d.pop("y").values
X = d.values.astype(float)
names = np.array(d.columns)

# Standard 4-df test on the top-200 SNPs, no exclusion
groups = em.ld_groups(X, 0.05)
s, _ = chi2(X, y)
cand = em.select_candidates(np.argsort(s)[::-1], groups, 200, 0)
ia, ib, tot, pos, valid = em.prepare_pairs(X[:, cand], y)
p = np.ones(len(ia))
p[valid] = em.lrt_4df(tot[valid], pos[valid])
sel = np.where(valid)[0][em.bh(p[valid]) < 0.05]
mhc = [names[cand[ia[k]]].startswith("snp6_") and names[cand[ib[k]]].startswith("snp6_") for k in sel]
print("Standard test, no exclusion: %d pairs selected, %d of them inside the MHC-like block (phantom)"
      % (len(sel), sum(mhc)))

# LD-aware scan: region-capped candidates, same-region pairs excluded
hits = ld_aware_scan(X, y, snp_names=list(names), n_candidates=200, region_cap=20)
print("LD-aware scan: %d pair(s) selected" % len(hits))
print(hits.to_string(index=False))
print("The planted interaction is snp2_10 x snp11_20.")
