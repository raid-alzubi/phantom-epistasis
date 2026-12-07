# ================================================================
# SIM-BENCH V2
#
# MODE "semi"  : semi-synthetic benchmark on the REAL genotypes
#   - real LD structure (all 1884 participants' genotypes)
#   - an MHC SNP (MAF 5-25%) is the causal "B27-like" variant; it and all
#     SNPs with r2 > 0.5 to it are REMOVED (untyped) -> phantom generator
#   - 2 planted trans epistatic pairs (different chromosomes) + 5 mains
#   - phenotypes re-simulated each replicate
#   - truth from real positions: TRUE if each SNP is within 1 Mb of a
#     planted SNP; PHANTOM(cis) if same chr and < 5 Mb apart
#   - LD-graph threshold sensitivity (r2 = 0.02 / 0.05 / 0.10 / 0.20)
#
# MODE "sens"  : synthetic sensitivity grid (fast methods M2/M3/M3b)
#   n in {1000, 1884, 4000} x epistasis in {0.6, 1.2} x hidden in {0, 3}
#
# Colab (after `pip install -e .`):
#   !BENCH_MODE=semi AS_DATA=snp_dataset_autosomal_clean.csv AS_ANN=snp_annotation.csv \
#     SIM_REPS=50 python scripts/08_sim_semi_sensitivity.py 2>&1 | tee run_sim_semi.log
#   !BENCH_MODE=sens SENS_REPS=30 python scripts/08_sim_semi_sensitivity.py 2>&1 | tee run_sim_sens.log
# ================================================================

import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from phantomepi import epi_methods as em   # pip install -e .
except ImportError:
    import epi_methods as em                   # file in the same folder

MODE = os.environ.get("BENCH_MODE", "semi")
OUT = os.environ.get("SIM_OUT", "sim_bench_v2_outputs")
REPS = int(os.environ.get("SIM_REPS", "50"))
SENS_REPS = int(os.environ.get("SENS_REPS", "30"))
N_CAND = int(os.environ.get("SIM_NCAND", "200"))
METHODS = os.environ.get("SIM_METHODS", "all")   # "fast" = M2/M3/M3b only (needed for large N_CAND)
TOPK = 10
LD_THRESHOLDS = [0.05, 0.02, 0.10, 0.20]          # first = default
GROUP_CAP = int(os.environ.get("SIM_GROUP_CAP", "0"))  # >0: max candidates per LD region
os.makedirs(OUT, exist_ok=True)
T0 = time.time()

SCEN = {"S0_phantom_only": (3.0, 0.0), "S1_epi_plus_phantom": (3.0, 1.2), "S2_epi_only": (0.0, 1.2)}


# ------------------------------------------------------------ scoring
def score(ranked, selected, ia, ib, cand, CHR, POS, planted, near_bp, cis_bp):
    a_idx, b_idx = cand[ia], cand[ib]

    def near(i, j):
        return CHR[i] == CHR[j] != "NA" and abs(POS[i] - POS[j]) < near_bp

    def true_id(p):
        a, b = a_idx[p], b_idx[p]
        for k, (A, B) in enumerate(planted):
            if (near(a, A) and near(b, B)) or (near(a, B) and near(b, A)):
                return k
        return -1

    def is_cis(p):
        a, b = a_idx[p], b_idx[p]
        return CHR[a] == CHR[b] != "NA" and abs(POS[a] - POS[b]) < cis_bp

    top = ranked[:TOPK]
    tids = [true_id(p) for p in top]
    r = {"Top10_true": sum(t >= 0 for t in tids), "Top10_phantom_cis": sum(is_cis(p) for p in top),
         "Recall_in_top10": len({t for t in tids if t >= 0}) / len(planted) if planted else np.nan}
    if selected is not None:
        sel = list(selected)
        sids = [true_id(p) for p in sel]
        n_true = sum(t >= 0 for t in sids)
        r.update({"N_selected": len(sel), "N_sel_phantom_cis": sum(is_cis(p) for p in sel),
                  "FDR": (len(sel) - n_true) / len(sel) if sel else 0.0,
                  "Power": len({t for t in sids if t >= 0}) / len(planted) if planted else np.nan,
                  "FWER": int(len(sel) - n_true > 0)})
    return r


def summarise(R, keys, fname):
    cols = [c for c in ["Top10_true", "Top10_phantom_cis", "Recall_in_top10", "N_selected",
                        "N_sel_phantom_cis", "FDR", "Power", "FWER"] if c in R]
    S = R.groupby(keys + ["Method"])[cols].mean().round(3)
    S.to_csv(os.path.join(OUT, fname))
    with pd.option_context("display.width", 230, "display.max_columns", 20, "display.max_rows", 500):
        print("\n", S)
    return S


# ============================================================ SEMI mode
def run_semi():
    DATA = os.environ.get("AS_DATA", "snp_dataset_autosomal_clean.csv")
    ANN = os.environ.get("AS_ANN", "snp_annotation.csv")
    df = pd.read_csv(DATA)
    df = df.drop(columns=[c for c in ["Unnamed: 0", "y"] if c in df.columns])
    X = df.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    miss = np.isnan(X).mean(0)
    X = np.where(np.isnan(X), np.nanmedian(X, 0), X)
    maf = np.minimum(X.mean(0) / 2, 1 - X.mean(0) / 2)
    keep = (miss <= 0.2) & (maf >= 0.01) & (X.std(0) > 0)
    X = np.clip(np.rint(X[:, keep]), 0, 2).astype(np.float32)
    names = np.array(df.columns)[keep]
    maf = maf[keep]
    ann = pd.read_csv(ANN, dtype={"CHR": str}).drop_duplicates("SNP").set_index("SNP").reindex(names)
    CHR = ann["CHR"].fillna("NA").astype(str).values
    POS = pd.to_numeric(ann["POS"], errors="coerce").fillna(-1e12).values
    n, p = X.shape
    mhc = (CHR == "6") & (POS >= 25e6) & (POS <= 34e6)
    hid_pool = np.where(mhc & (maf >= 0.05) & (maf <= 0.25))[0]
    epi_pool = np.where(~mhc & (maf >= 0.10) & (CHR != "NA"))[0]
    print("SEMI | samples %d | SNPs %d | MHC %d | hidden-variant pool %d | XGBoost %s"
          % (n, p, mhc.sum(), len(hid_pool), em.HAS_XGB))

    groups_all = {t: em.ld_groups(X, t) for t in LD_THRESHOLDS}
    print("LD graphs for thresholds %s computed (%.0fs)" % (LD_THRESHOLDS, time.time() - T0))
    Zm = (X[:, mhc] - X[:, mhc].mean(0)) / (X[:, mhc].std(0) + 1e-8)
    mhc_idx = np.where(mhc)[0]

    rows = []
    for si, (sname, (hidden, epi)) in enumerate(SCEN.items()):
        for rep in range(REPS):
            rng = np.random.RandomState(7000 + 100 * si + rep)
            h = rng.choice(hid_pool)
            zh = (X[:, h] - X[:, h].mean()) / (X[:, h].std() + 1e-8)
            r2h = ((Zm.T @ zh) / n) ** 2
            removed = set(mhc_idx[r2h > 0.5]) | {h}
            carrier = (X[:, h] > 0).astype(float)

            chosen = []
            while len(chosen) < 9:
                j = rng.choice(epi_pool)
                if all(CHR[j] != CHR[c] for c in chosen[:4]) or len(chosen) >= 4:
                    if all(CHR[j] != CHR[c] or abs(POS[j] - POS[c]) > 5e6 for c in chosen):
                        chosen.append(j)
            pairs = [(chosen[0], chosen[1]), (chosen[2], chosen[3])]
            mains = chosen[4:9]
            eta = hidden * carrier + 0.3 * X[:, mains].sum(1)
            for a, b in pairs:
                eta = eta + epi * ((X[:, a] > 0) & (X[:, b] > 0))
            eta = eta - np.median(eta)
            y = (rng.rand(n) < 1 / (1 + np.exp(-eta))).astype(int)

            kept = np.array([j for j in range(p) if j not in removed])
            s, _ = chi2(X[:, kept], y)
            cand = em.select_candidates(kept[np.argsort(np.nan_to_num(s))[::-1]],
                                        groups_all[LD_THRESHOLDS[0]], N_CAND, GROUP_CAP)
            Gc = X[:, cand]
            ia, ib, tot, pos, valid = em.prepare_pairs(Gc, y)
            groups = {"r2_%.2f" % t: groups_all[t][cand] for t in LD_THRESHOLDS}
            res = em.run_all(Gc, y, ia, ib, valid, tot, pos, groups, rng, which=METHODS)
            planted = pairs if epi > 0 else []
            for m, (ranked, selected) in res.items():
                r = score(ranked, selected, ia, ib, cand, CHR, POS, planted, 1e6, 5e6)
                r.update({"Scenario": sname, "Rep": rep + 1, "Method": m,
                          "HiddenMAF": float(maf[h]), "N_removed": len(removed)})
                rows.append(r)
            print("%s rep %d (%.0fs)" % (sname, rep + 1, time.time() - T0), flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "semi_all_reps.csv"), index=False)
    summarise(pd.DataFrame(rows), ["Scenario"], "semi_summary.csv")


# ============================================================ SENS mode
def haps(rng, n, m, rho):
    h = np.zeros((n, m), np.int8)
    h[:, 0] = rng.rand(n) < 0.3
    for j in range(1, m):
        flip = rng.rand(n) > rho
        h[:, j] = np.where(flip, rng.rand(n) < rng.uniform(.15, .5), h[:, j - 1])
    return h


def synth(rng, n, hidden, epi, n_blocks=40, bsize=25, mhc_size=150):
    h1, h2 = haps(rng, n, mhc_size, 0.9), haps(rng, n, mhc_size, 0.9)
    H = ((h1[:, 70] & h1[:, 80]) + (h2[:, 70] & h2[:, 80])) > 0
    mhcG = np.delete(h1 + h2, [70, 80], 1)
    blocks = [haps(rng, n, bsize, 0.85) + haps(rng, n, bsize, 0.85) for _ in range(n_blocks)]
    G = np.hstack([mhcG] + blocks).astype(np.float32)
    region = np.concatenate([[0] * mhcG.shape[1]] + [[b + 1] * bsize for b in range(n_blocks)])
    off = mhcG.shape[1]
    blk = rng.choice(n_blocks, 9, replace=False)
    pos_ = lambda b: off + b * bsize + rng.randint(3, bsize - 3)
    pairs = [(pos_(blk[0]), pos_(blk[1])), (pos_(blk[2]), pos_(blk[3]))]
    mains = [pos_(b) for b in blk[4:9]]
    eta = hidden * H + 0.3 * G[:, mains].sum(1)
    for a, b in pairs:
        eta = eta + epi * ((G[:, a] > 0) & (G[:, b] > 0))
    eta = eta - np.median(eta)
    y = (rng.rand(n) < 1 / (1 + np.exp(-eta))).astype(int)
    return G, y, region.astype(str), np.arange(G.shape[1]) * 1000.0, pairs


def run_sens():
    grid = [(n, e, h) for n in (1000, 1884, 4000) for e in (0.6, 1.2) for h in (0.0, 3.0)]
    if os.environ.get("SENS_GRID"):          # e.g. "1884:1.2:3.0" for a single config
        grid = [tuple(float(v) if i else int(v) for i, v in enumerate(c.split(":")))
                for c in os.environ["SENS_GRID"].split(",")]
    print("Candidate selection: %s" % ("region-capped (max %d per LD region)" % GROUP_CAP
                                         if GROUP_CAP else "plain top-%d" % N_CAND))
    print("SENS | %d configs x %d reps | fast methods M2/M3/M3b" % (len(grid), SENS_REPS))
    rows = []
    for gi, (n, epi, hidden) in enumerate(grid):
        for rep in range(SENS_REPS):
            rng = np.random.RandomState(9000 + 100 * gi + rep)
            G, y, CHR, POS, pairs = synth(rng, n, hidden, epi)
            s, _ = chi2(G, y)
            gfull = {t: em.ld_groups(G, t) for t in LD_THRESHOLDS}
            cand = em.select_candidates(np.argsort(np.nan_to_num(s))[::-1], gfull[LD_THRESHOLDS[0]],
                                        N_CAND, GROUP_CAP)
            Gc = G[:, cand]
            ia, ib, tot, pos, valid = em.prepare_pairs(Gc, y)
            groups = {"r2_%.2f" % t: gfull[t][cand] for t in LD_THRESHOLDS}
            res = em.run_all(Gc, y, ia, ib, valid, tot, pos, groups, rng, which="fast")
            for m, (ranked, selected) in res.items():
                r = score(ranked, selected, ia, ib, cand, CHR, POS, pairs, 1e12, 1e12)
                r.update({"N": n, "Epistasis": epi, "Hidden": hidden, "Rep": rep + 1, "Method": m})
                rows.append(r)
        print("config %d/%d n=%d epi=%.1f hidden=%.1f (%.0fs)" % (gi + 1, len(grid), n, epi, hidden,
                                                                 time.time() - T0), flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "sens_all_reps.csv"), index=False)
    R = pd.DataFrame(rows)
    S = summarise(R, ["N", "Epistasis", "Hidden"], "sens_summary.csv").reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for m, ls in (("M2_LRT4df_noCisFilter", ":"), ("M3_LRT4df_LDgraph", "-"), ("M3b_LRT1df_LDgraph", "--")):
        for e, c in ((0.6, "#8FAADC"), (1.2, "#1F4E79")):
            d = S[(S.Method == m) & (S.Epistasis == e) & (S.Hidden == 3.0)].sort_values("N")
            axes[0].plot(d.N, d.Power, ls, color=c, marker="o", label="%s, epi=%.1f" % (m.split("_")[0], e))
            axes[1].plot(d.N, d.FDR, ls, color=c, marker="o")
    axes[0].set_title("Power (with hidden variant)"); axes[0].set_xlabel("n"); axes[0].legend(fontsize=7)
    axes[1].set_title("FDR (with hidden variant)"); axes[1].set_xlabel("n")
    axes[1].axhline(em.ALPHA, color="red", lw=0.8)
    th = S[(S.Hidden == 3.0) & (S.Epistasis == 1.2) & (S.N == 1884) & S.Method.str.startswith("M3")]
    axes[2].bar(range(len(th)), th.FDR, color="#4C72B0")
    axes[2].set_xticks(range(len(th))); axes[2].set_xticklabels(th.Method.str.replace("_LDgraph", ""), rotation=60, fontsize=7)
    axes[2].set_title("FDR by method / LD threshold (n=1884)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "sens_power_fdr.png"), dpi=150); plt.close()
    print("Plot: sens_power_fdr.png")


if MODE in ("semi", "both"):
    run_semi()
if MODE in ("sens", "both"):
    run_sens()
print("\nTotal %.1f min | outputs in %s" % ((time.time() - T0) / 60, OUT))
