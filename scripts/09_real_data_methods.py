# ================================================================
# REAL-DATA METHODS: run all interaction-detection methods on the AS
# data and classify every reported pair by its TRUE genomic location
# (from snp_annotation.csv), which the methods themselves never see:
#
#   MHC-MHC   : both SNPs in the extended MHC (chr6 25-34 Mb, GRCh38)
#   cis       : same chromosome, < 5 Mb apart (includes MHC-MHC)
#   trans     : different chromosomes or >= 5 Mb apart
#
# Also reports how well the data-driven LD-graph regions (used by M3/M3b)
# agree with true positions.
#
# Colab (after `pip install -e .`):
#   !AS_DATA=snp_dataset_autosomal_clean.csv AS_ANN=snp_annotation.csv \
#     python scripts/09_real_data_methods.py 2>&1 | tee run_real_methods.log
# ================================================================

import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2
try:
    from phantomepi import epi_methods as em   # pip install -e .
except ImportError:
    import epi_methods as em                   # file in the same folder

DATA = os.environ.get("AS_DATA", "snp_dataset_autosomal_clean.csv")
ANN = os.environ.get("AS_ANN", "snp_annotation.csv")
OUT = os.environ.get("AS_OUT", "real_methods_outputs")
N_CAND = int(os.environ.get("AS_NCAND", "200"))
LD_GROUP_R2 = 0.05
CIS_BP = 5_000_000
MHC = ("6", 25_000_000, 34_000_000)
TOPK = (10, 50)
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
rng = np.random.RandomState(42)

df = pd.read_csv(DATA)
df = df.drop(columns=[c for c in ["Unnamed: 0"] if c in df.columns])
y = pd.to_numeric(df.pop("y")).values.astype(int)
X = df.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
miss = np.isnan(X).mean(0)
X = np.where(np.isnan(X), np.nanmedian(X, 0), X)
maf = np.minimum(X.mean(0) / 2, 1 - X.mean(0) / 2)
keep = (miss <= 0.2) & (maf >= 0.01) & (X.std(0) > 0)
X = np.clip(np.rint(X[:, keep]), 0, 2).astype(np.float32)
names = np.array(df.columns)[keep]

ann = pd.read_csv(ANN, dtype={"CHR": str}).drop_duplicates("SNP").set_index("SNP").reindex(names)
CHR = ann["CHR"].fillna("NA").astype(str).values
POS = pd.to_numeric(ann["POS"], errors="coerce").fillna(-1e12).values
GEN = ann["GENES"].fillna("").values
print("Samples %d | SNPs %d | candidates %d | XGBoost %s" % (len(y), X.shape[1], N_CAND, em.HAS_XGB))

grp_all = em.ld_groups(X, LD_GROUP_R2)
print("LD-graph regions computed (%.0fs)" % (time.time() - T0))

s, _ = chi2(X, y)
order = np.argsort(np.nan_to_num(s))[::-1]
GROUP_CAP = int(os.environ.get("AS_GROUP_CAP", "0"))   # 0 = plain top-N (V1 behaviour)
if GROUP_CAP > 0:
    # Region-capped selection: at most GROUP_CAP candidates per LD-graph region,
    # so one dominant region (MHC) cannot fill the whole candidate set.
    cnt, sel = {}, []
    for j in order:
        g_ = grp_all[j]
        if cnt.get(g_, 0) < GROUP_CAP:
            sel.append(j)
            cnt[g_] = cnt.get(g_, 0) + 1
        if len(sel) == N_CAND:
            break
    cand = np.array(sel)
    print("Region-capped candidate selection: max %d SNPs per LD region" % GROUP_CAP)
else:
    cand = order[:N_CAND]
Gc = X[:, cand]
ia, ib, tot, pos, valid = em.prepare_pairs(Gc, y)

c_chr, c_pos = CHR[cand], POS[cand]
in_mhc = (c_chr == MHC[0]) & (c_pos >= MHC[1]) & (c_pos <= MHC[2])
pair_mhc = in_mhc[ia] & in_mhc[ib]
pair_cis = (c_chr[ia] == c_chr[ib]) & (np.abs(c_pos[ia] - c_pos[ib]) < CIS_BP)
print("Candidates in MHC: %d / %d | valid pairs: %d | of which cis by position: %d (MHC-MHC %d)"
      % (in_mhc.sum(), len(cand), valid.sum(), (valid & pair_cis).sum(), (valid & pair_mhc).sum()))

# agreement of the data-driven LD graph with true positions
g = grp_all[cand]
same_grp = g[ia] == g[ib]
v = valid
print("LD-graph vs positions (valid pairs): cis pairs flagged by LD graph: %.1f%% | "
      "trans pairs wrongly flagged: %.1f%%"
      % (100 * (same_grp & pair_cis & v).sum() / max((pair_cis & v).sum(), 1),
         100 * (same_grp & ~pair_cis & v).sum() / max((~pair_cis & v).sum(), 1)))

res = em.run_all(Gc, y, ia, ib, valid, tot, pos, {"r2_0.05": g}, rng, which="all")
print("Methods done (%.0fs)" % (time.time() - T0))

rows, tops = [], []
for m, (ranked, selected) in res.items():
    r = {"Method": m}
    for k in TOPK:
        t = np.array(ranked[:k])
        r["Top%d_MHC-MHC" % k] = int(pair_mhc[t].sum())
        r["Top%d_cis" % k] = int(pair_cis[t].sum())
        r["Top%d_trans" % k] = int((~pair_cis[t]).sum())
    if selected is not None:
        sel = np.array(sorted(selected), dtype=int)
        r.update({"N_selected": len(sel), "Sel_MHC-MHC": int(pair_mhc[sel].sum()) if len(sel) else 0,
                  "Sel_cis": int(pair_cis[sel].sum()) if len(sel) else 0,
                  "Sel_trans": int((~pair_cis[sel]).sum()) if len(sel) else 0})
        r["Sel_cis_fraction"] = r["Sel_cis"] / len(sel) if len(sel) else np.nan
    rows.append(r)
    for rank, p_ in enumerate(ranked[:10]):
        a, b = cand[ia[p_]], cand[ib[p_]]
        tops.append({"Method": m, "Rank": rank + 1, "SNP_A": names[a], "GENE_A": GEN[a],
                     "CHR_A": CHR[a], "POS_A": POS[a], "SNP_B": names[b], "GENE_B": GEN[b],
                     "CHR_B": CHR[b], "POS_B": POS[b],
                     "Class": "MHC-MHC" if pair_mhc[p_] else ("cis" if pair_cis[p_] else "trans"),
                     "Selected": (selected is not None and p_ in selected)})

S = pd.DataFrame(rows)
S.to_csv(os.path.join(OUT, "real_methods_summary.csv"), index=False)
T = pd.DataFrame(tops)
T.to_csv(os.path.join(OUT, "real_methods_top10_pairs.csv"), index=False)
with pd.option_context("display.width", 220, "display.max_columns", 30):
    print("\n", S.to_string(index=False))
    print("\nTop-5 pairs per method:")
    print(T[T.Rank <= 5][["Method", "Rank", "SNP_A", "GENE_A", "SNP_B", "GENE_B", "Class", "Selected"]]
          .to_string(index=False))

sel_trans = []
for m in ("M3_LRT4df_LDgraph", "M3b_LRT1df_LDgraph"):
    ranked, selected = res[m]
    for p_ in selected:
        a, b = cand[ia[p_]], cand[ib[p_]]
        sel_trans.append({"Method": m, "SNP_A": names[a], "GENE_A": GEN[a], "CHR_A": CHR[a],
                          "SNP_B": names[b], "GENE_B": GEN[b], "CHR_B": CHR[b],
                          "Class": "MHC-MHC" if pair_mhc[p_] else ("cis" if pair_cis[p_] else "trans")})
pd.DataFrame(sel_trans).to_csv(os.path.join(OUT, "proposed_selected_pairs.csv"), index=False)

# p / q values of the top trans pairs for the proposed tests
vidx = np.where(valid)[0]
trans_mask = valid & (g[ia] != g[ib])
tidx = np.where(trans_mask)[0]
p4 = em.lrt_4df(tot[tidx], pos[tidx]); p1 = em.lrt_1df(tot[tidx], pos[tidx])
q4, q1 = em.bh(p4), em.bh(p1)
P = pd.DataFrame({"SNP_A": names[cand[ia[tidx]]], "GENE_A": GEN[cand[ia[tidx]]], "CHR_A": CHR[cand[ia[tidx]]],
                  "SNP_B": names[cand[ib[tidx]]], "GENE_B": GEN[cand[ib[tidx]]], "CHR_B": CHR[cand[ib[tidx]]],
                  "P_4df": p4, "Q_4df": q4, "P_1df": p1, "Q_1df": q1,
                  "MHC_x_ERAP1": [(in_mhc[ia[t]] and "ERAP1" in GEN[cand[ib[t]]]) or
                                  (in_mhc[ib[t]] and "ERAP1" in GEN[cand[ia[t]]]) for t in tidx]})
P.sort_values("P_1df").to_csv(os.path.join(OUT, "proposed_trans_pairs_pvalues.csv"), index=False)
print("\nTrans pairs tested by the proposed method: %d | MHC x ERAP1 pairs among them: %d"
      % (len(P), int(P.MHC_x_ERAP1.sum())))
print("Top 10 trans pairs (1-df test):")
print(P.sort_values("P_1df").head(10).round(6).to_string(index=False))
if P.MHC_x_ERAP1.any():
    e = P[P.MHC_x_ERAP1]
    print("MHC x ERAP1 pairs: min P_1df = %.2e | median P_1df = %.3f | fraction P_1df<0.05 = %.2f"
          % (e.P_1df.min(), e.P_1df.median(), (e.P_1df < 0.05).mean()))
print("\nPairs selected by the proposed methods: %d (see proposed_selected_pairs.csv)" % len(sel_trans))
print("Total %.1f min | outputs in %s" % ((time.time() - T0) / 60, OUT))
