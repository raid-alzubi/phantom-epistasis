# ================================================================
# make_figures.py : publication figures from the saved CSV outputs
#
# Output (BMC Bioinformatics numbering): Fig1-Fig6 used in the manuscript (Fig7 decision curve is no longer used);
# each as 300 dpi LZW TIFF + PDF + PNG preview.
# Width: 7.5 in (PLOS full width) or 5.2 in. Colour-blind-safe palette.
#
# Default input folders (change with environment variables if needed):
#   SIM_V1   = sim_bench_outputs        (sim_bench_summary.csv)
#   SIM_SENS = sim_bench_v2_outputs     (sens_summary.csv)
#   SIM_SEMI = sim_semi_capped          (semi_summary.csv; no longer used by Fig2)
#   SEMI_V2  = additional_file_2.csv    (100-replicate factorial; Fig2B)
#   REAL     = real_methods_outputs     (real_methods_summary.csv)
#   REAL_CAP = real_methods_capped      (real_methods_summary.csv)
#   V8       = as_v8_1_outputs          (A_association_all.csv, D_decision_curve.png)
#   V7       = as_v7_outputs            (folds.csv)
#   PITFALLS = pitfalls_outputs         (pitfalls_summary.csv)
#
#   !python make_figures.py
# ================================================================

import os, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

P = {k: os.environ.get(k, v) for k, v in {
    "SIM_V1": "sim_bench_outputs", "SIM_SENS": "sim_bench_v2_outputs",
    "SIM_SEMI": "sim_semi_capped", "REAL": "real_methods_outputs",
    "REAL_CAP": "real_methods_capped", "V8": "as_v8_1_outputs",
    "V7": "as_v7_outputs", "PITFALLS": "pitfalls_outputs",
    "SEMI_V2": "additional_file_2.csv"}.items()}
OUT = os.environ.get("FIG_OUT", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
# Okabe-Ito
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
     "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#999999", "black": "#000000"}
LABEL = {"M1_IG_synergy_perm": "M1 Synergy", "M2_LRT_noCisFilter": "M2 LRT (no filter)",
         "M2_LRT4df_noCisFilter": "M2 LRT (no filter)", "M3_LRT_LDgraph_PROPOSED": "M3 LRT + LD graph",
         "M3_LRT4df_LDgraph": "M3 4-df + LD graph", "M3b_LRT1df_LDgraph": "M3b 1-df + LD graph",
         "M4_Tree_cooccurrence": "M4 Tree co-occur.", "M5_L1_products": "M5 L1 products",
         "M6_XGB_SHAP_interaction": "M6 SHAP interaction"}
MCOL = {"M1": C["orange"], "M2": C["red"], "M3": C["blue"], "M3b": C["sky"], "M4": C["green"],
        "M5": C["purple"], "M6": C["black"]}
made = []


def mcolor(m):
    return MCOL[m.split("_")[0]]


BMC_NAMES={"FigS1_manhattan":"Fig5_manhattan","Fig5_prediction_pitfalls":"Fig6_prediction_pitfalls","FigS2_decision_curve":"Fig7_decision_curve"}
def save(fig, name):
    name = BMC_NAMES.get(name, name)
    for ext, kw in (("tif", {"dpi": 300, "pil_kwargs": {"compression": "tiff_lzw"}}),
                    ("pdf", {}), ("png", {"dpi": 150})):
        fig.savefig(os.path.join(OUT, "%s.%s" % (name, ext)), bbox_inches="tight", **kw)
    plt.close(fig)
    made.append(name)
    print("saved", name)


def have(*paths):
    miss = [p for p in paths if not os.path.exists(p)]
    if miss:
        print("SKIP (missing):", ", ".join(miss))
    return not miss


# ---------------------------------------------------------------- Fig 1
def fig1_framework():
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
    steps = [("Genotype QC", "HWE in controls\nmissingness, MAF\nautosomes only"),
             ("LD-graph regions", "edges r$^2$ > 0.05\nconnected components\n(genotypes only)"),
             ("Candidates", "$\\chi^2$ ranking\nmax 20 SNPs\nper LD region"),
             ("Pair filters", "all 9 cells $\\geq$ 3\ndirect r$^2$ < 0.5"),
             ("Cis exclusion", "drop pairs in the\nsame LD region"),
             ("Interaction test", "main-effect-adjusted\nLRT (4-df / 1-df)\nBH q < 0.05")]
    w, gap, y = 14.2, 2.6, 6
    for i, (t, d) in enumerate(steps):
        x = 1 + i * (w + gap)
        col = C["blue"] if t in ("LD-graph regions", "Cis exclusion") else C["grey"]
        ax.add_patch(FancyBboxPatch((x, y), w, 18, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="white", ec=col, lw=2.4 if col == C["blue"] else 1.0,
                                    ls="--" if col == C["blue"] else "-"))
        ax.text(x + w / 2, y + 14.5, ({"LD-graph regions": "LD regions"}.get(t, t)) + (" *" if col == C["blue"] else ""), ha="center", va="center", fontweight="bold", fontsize=7.5,
                color=C["blue"] if col == C["blue"] else "black")
        ax.text(x + w / 2, y + 6.8, d, ha="center", va="center", fontsize=6.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.3, y + 9), xytext=(x + w + 0.5, y + 9),
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))
    ax.text(50, 1.5, "* Steps that remove cis pairs without an external genetic map",
            ha="center", fontsize=6.5, color=C["blue"])
    save(fig, "Fig1_framework")


# ---------------------------------------------------------------- Fig 2
def fig2_benchmark():
    """A: synthetic S0 (top-10 phantom pairs); B: semi-synthetic factorial S0, 100 replicates
    (top-10 cis pairs without exclusion and with the LD graph); C: synthetic S1 FDR vs power."""
    f1 = os.path.join(P["SIM_V1"], "sim_bench_summary.csv")
    f2 = P["SEMI_V2"]
    if not have(f1, f2):
        return
    A = pd.read_csv(f1); B = pd.read_csv(f2)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.9))
    d = A[A.Scenario == "S0_phantom_only"].copy()
    d["lab"] = d.Method.map(LABEL)
    d = d.sort_values("Top10_phantom_cis")
    axes[0].barh(d.lab, d.Top10_phantom_cis, color=[mcolor(m) for m in d.Method])
    for yv, v in enumerate(d.Top10_phantom_cis):
        axes[0].text(v + 0.1, yv, "%.2f" % v, va="center", fontsize=6)
    axes[0].set_xlim(0, 11); axes[0].set_xlabel("Phantom pairs in top 10")
    axes[0].set_title("A  Synthetic, S0", loc="left")
    s0 = B[(B.Scenario == "S0") & B.Filter.isin(["none", "ldgraph"])]
    names = [("M1b_boot", "M1b synergy (bootstrap)", "M1"), ("M2_4df", "LRT 4-df", "M2"),
             ("M3b_1df", "LRT 1-df", "M3b"), ("M5cv", "M5 L1 (tuned)", "M5"),
             ("M4", "M4 tree co-occur.", "M4"), ("M6", "M6 SHAP interaction", "M6")]
    ylab, vn, vl, cols = [], [], [], []
    for key, lab, ck in names:
        r_n = s0[(s0.Method == key) & (s0.Filter == "none")]
        r_l = s0[(s0.Method == key) & (s0.Filter == "ldgraph")]
        if len(r_n) and len(r_l):
            ylab.append(lab); vn.append(float(r_n.Top10Cis.iloc[0])); vl.append(float(r_l.Top10Cis.iloc[0]))
            cols.append(MCOL[ck])
    yy = np.arange(len(ylab))
    axes[1].barh(yy + 0.2, vn, height=0.38, color=cols, label="No exclusion")
    axes[1].barh(yy - 0.2, vl, height=0.38, color=cols, alpha=0.45, hatch="///", edgecolor="white",
                 label="LD-graph exclusion")
    for yv, (a_, b_) in enumerate(zip(vn, vl)):
        axes[1].text(a_ + 0.08, yv + 0.2, "%.2f" % a_, va="center", fontsize=6)
        axes[1].text(b_ + 0.08, yv - 0.2, "%.2f" % b_, va="center", fontsize=6)
    axes[1].set_yticks(yy); axes[1].set_yticklabels(ylab)
    axes[1].set_xlim(0, 7.5); axes[1].set_xlabel("cis pairs in top 10")
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=C["grey"], label="No exclusion"),
                            Patch(facecolor=C["grey"], alpha=0.45, hatch="///", edgecolor="white",
                                  label="LD-graph exclusion")],
                   frameon=False, fontsize=6, loc="center right", bbox_to_anchor=(1.08, 0.66))
    axes[1].set_title("B  Semi-synthetic, S0 (100 reps)", loc="left")
    d = A[A.Scenario == "S1_epi_plus_phantom"].dropna(subset=["FDR"]).copy()
    for _, r in d.iterrows():
        axes[2].scatter(r.FDR, r.Power, s=40, color=mcolor(r.Method), zorder=3)
        axes[2].annotate(LABEL[r.Method].split(" ")[0], (r.FDR, r.Power), xytext=(4, 3),
                         textcoords="offset points", fontsize=6.5)
    axes[2].set_xlim(-0.05, 1.05); axes[2].set_ylim(-0.05, 1.05)
    axes[2].axvline(0.05, color=C["grey"], lw=0.7, ls="--")
    axes[2].set_xlabel("FDR"); axes[2].set_ylabel("Power")
    axes[2].set_title("C  Synthetic, S1", loc="left")
    plt.tight_layout()
    save(fig, "Fig2_benchmark")


# ---------------------------------------------------------------- Fig 3
def fig3_sensitivity():
    f = os.path.join(P["SIM_SENS"], "sens_summary.csv")
    if not have(f):
        return
    S = pd.read_csv(f)
    S = S[~S.Method.str.contains("_r2_")]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5))
    meths = ["M2_LRT4df_noCisFilter", "M3_LRT4df_LDgraph", "M3b_LRT1df_LDgraph"]
    for m in meths:
        d = S[(S.Method == m) & (S.Epistasis == 1.2) & (S.Hidden == 3.0)].sort_values("N")
        axes[0].plot(d.N, d.N_selected, "-o", ms=3, color=mcolor(m), label=LABEL[m])
        axes[1].plot(d.N, d.FDR, "-o", ms=3, color=mcolor(m))
        for h, ls in ((3.0, "-"), (0.0, ":")):
            if m == "M2_LRT4df_noCisFilter":
                continue
            d2 = S[(S.Method == m) & (S.Epistasis == 1.2) & (S.Hidden == h)].sort_values("N")
            axes[2].plot(d2.N, d2.Power, ls, marker="o", ms=3, color=mcolor(m))
    axes[0].set_ylabel("Pairs selected per replicate"); axes[0].set_title("A  Selections (untyped variant)", loc="left")
    axes[1].axhline(0.05, color=C["grey"], lw=0.7, ls="--")
    axes[1].set_ylabel("FDR"); axes[1].set_title("B  FDR (untyped variant)", loc="left")
    axes[2].set_ylabel("Power"); axes[2].set_title("C  Power (solid: untyped; dotted: none)", loc="left")
    for ax in axes:
        ax.set_xlabel("Sample size"); ax.set_xticks([1000, 1884, 4000])
    axes[0].legend(frameon=False)
    plt.tight_layout()
    save(fig, "Fig3_sensitivity")


# ---------------------------------------------------------------- Fig 4
def fig4_real():
    f1 = os.path.join(P["REAL"], "real_methods_summary.csv")
    f2 = os.path.join(P["REAL_CAP"], "real_methods_summary.csv")
    if not have(f1, f2):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), sharey=True)
    order = ["M1_IG_synergy_perm", "M2_LRT4df_noCisFilter", "M4_Tree_cooccurrence", "M5_L1_products",
             "M6_XGB_SHAP_interaction", "M3_LRT4df_LDgraph", "M3b_LRT1df_LDgraph"]
    for ax, f, title in ((axes[0], f1, "A  Plain top-200 candidates"),
                         (axes[1], f2, "B  Region-capped candidates")):
        D = pd.read_csv(f).set_index("Method").reindex([m for m in order if m in pd.read_csv(f).Method.values])
        mhc = D["Top10_MHC-MHC"].values
        cis_other = (D["Top10_cis"] - D["Top10_MHC-MHC"]).clip(lower=0).values
        trans = D["Top10_trans"].values
        y = np.arange(len(D))
        ax.barh(y, mhc, color=C["red"], label="MHC-MHC")
        ax.barh(y, cis_other, left=mhc, color=C["orange"], label="Other cis (<5 Mb)")
        ax.barh(y, trans, left=mhc + cis_other, color=C["sky"], label="Trans")
        ax.set_yticks(y); ax.set_yticklabels([LABEL[m] for m in D.index])
        ax.set_xlim(0, 10); ax.set_xlabel("Top-10 pairs"); ax.set_title(title, loc="left")
        ax.invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.04))
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "Fig4_real_data_methods")


# ---------------------------------------------------------------- Fig 5
def fig5_manhattan():
    f = os.path.join(P["V8"], "A_association_all.csv")
    if not have(f):
        return
    A = pd.read_csv(f, dtype={"CHR": str})
    A = A[A.CHR.isin([str(c) for c in range(1, 23)])].copy()
    A["c"] = A.CHR.astype(int)
    A = A.sort_values(["c", "POS"])
    off, ticks, xs = 0, [], np.zeros(len(A))
    for c in range(1, 23):
        m = (A.c == c).values
        if m.sum() == 0:
            continue
        xs[m] = A.POS.values[m] + off
        ticks.append((off + A.POS.values[m].mean(), str(c)))
        off += A.POS.values[m].max() + 2e7
    A["x"] = xs
    A["lp"] = -np.log10(A.P.clip(lower=1e-300))
    bonf = 0.05 / len(A)
    cap = 40
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    for c in range(1, 23):
        d = A[A.c == c]
        ax.scatter(d.x, d.lp.clip(upper=cap), s=3, color=C["blue"] if c % 2 else C["sky"], lw=0)
    mh = A[A.MHC] if "MHC" in A else A.iloc[0:0]
    ax.scatter(mh.x, mh.lp.clip(upper=cap), s=3, color=C["red"], lw=0, label="MHC")
    ax.axhline(-np.log10(bonf), color=C["grey"], lw=0.7, ls="--")
    r = A[A.SNP.isin(["rs27044", "rs30187"])].sort_values("P")
    if len(r):
        ax.annotate("ERAP1\n(rs27044, rs30187)", (r.x.iloc[0], r.lp.iloc[0]), xytext=(25, 18),
                    textcoords="offset points", fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([l for _, l in ticks])
    ax.set_xlabel("Chromosome"); ax.set_ylabel("$-\\log_{10} P$ (capped at %d)" % cap)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "FigS1_manhattan")


# ---------------------------------------------------------------- Fig 6
def fig6_prediction_pitfalls():
    f1 = os.path.join(P["V7"], "folds.csv")
    f2 = os.path.join(P["PITFALLS"], "pitfalls_summary.csv")
    if not have(f1, f2):
        return
    R = pd.read_csv(f1)
    T = pd.read_csv(f2)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    g = R.groupby("Model").AUC
    s = pd.DataFrame({"m": g.mean(), "sd": g.std(), "n": g.size()}).sort_values("m")
    # Nadeau-Bengio corrected SE for repeated k-fold CV (n_test/n_train = 1/4 for 5-fold)
    se = s.sd * np.sqrt(1.0 / s.n + 0.25)
    names = {"ENSEMBLE(GBM+RF)": "Ensemble (GBM+RF)", "ENSEMBLE(bestLR+GBM+RF)": "Ensemble (LR+GBM+RF)",
             "REF_LightGBM_default": "LightGBM (reference)", "GBM_tuned": "LightGBM (tuned)",
             "RandomForest": "Random forest", "LR_add": "L1-LR additive", "LR_onehot": "L1-LR one-hot",
             "LR_add+hla": "L1-LR additive + HLA", "LR_onehot+hla": "L1-LR one-hot + HLA"}
    y = np.arange(len(s))
    axes[0].errorbar(s.m, y, xerr=1.96 * se, fmt="o", ms=3, color=C["blue"], ecolor=C["grey"], capsize=2)
    axes[0].set_yticks(y); axes[0].set_yticklabels([names.get(i, i) for i in s.index])
    axes[0].set_xlabel("AUC (mean $\\pm$ 1.96 corrected SE)")
    axes[0].set_title("A  Nested CV, QC'd data", loc="left")
    short = {"P0": "P0 Correct", "P1": "P1 Selection before CV", "P2": "P2 P1 + permuted labels",
             "P3": "P3 Correct + permuted labels", "P4 ": "P4 Tuning on test folds",
             "P4'": "P4' Honest tuning", "P5 ": "P5 Untuned LR", "P5'": "P5' Tuned LR",
             "P6": "P6 No HWE/X QC"}
    lab = []
    for p in T.Protocol:
        lab.append(next((v for k, v in short.items() if p.startswith(k)), p[:28]))
    bad = ("P1", "P2", "P4 ", "P5 ", "P6")
    cols = [C["red"] if p.startswith(bad) else C["blue"] for p in T.Protocol]
    yy = np.arange(len(T))[::-1]
    bars = axes[1].barh(yy, T.AUC_mean, xerr=T.AUC_sd, color=cols, ecolor="black", error_kw={"lw": 0.6, "capsize": 2})
    for bar, p in zip(bars, T.Protocol):          # hatch = protocol with an error (greyscale-safe)
        if p.startswith(bad):
            bar.set_hatch("////"); bar.set_edgecolor("black")
    axes[1].axvline(0.5, color="black", lw=0.6)
    axes[1].axvline(T.AUC_mean.iloc[0], color=C["blue"], lw=0.6, ls="--")
    axes[1].set_yticks(yy); axes[1].set_yticklabels(lab)
    axes[1].set_xlim(0.45, 0.95); axes[1].set_xlabel("AUC (mean $\\pm$ SD)")
    axes[1].set_title("B  Correct (solid) vs flawed (hatched) protocols", loc="left")
    plt.tight_layout()
    save(fig, "Fig5_prediction_pitfalls")


# ---------------------------------------------------------------- Fig 7
def fig7_dca(prior=0.10):
    fs = os.path.join(P["V8"], "D_oof_scores.csv")
    if os.path.exists(fs):
        D = pd.read_csv(fs)
        y = D.pop("y").values
        Ps = y.mean()
        pts = np.linspace(0.02, 0.5, 49)
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        cols = [C["grey"], C["orange"], C["blue"]]
        for (name, p), col in zip(D.items(), cols):
            lr_ = (p / (1 - p + 1e-12)) / (Ps / (1 - Ps))
            q = lr_ * prior / (1 - prior) / (1 + lr_ * prior / (1 - prior))
            nb = [(q[y == 1] >= t).mean() * prior - (q[y == 0] >= t).mean() * (1 - prior) * t / (1 - t) for t in pts]
            ax.plot(pts, nb, color=col, label=name)
        ax.plot(pts, prior - (1 - prior) * pts / (1 - pts), "--", color="black", lw=0.7, label="Treat all")
        ax.axhline(0, color=C["grey"], lw=0.7, label="Treat none")
        ax.set_ylim(-0.02, prior + 0.01); ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
        ax.legend(frameon=False)
        save(fig, "FigS2_decision_curve")
        return
    f = os.path.join(P["V8"], "D_decision_curve.png")
    if have(f):
        shutil.copy(f, os.path.join(OUT, "Fig7_decision_curve_FROM_V8.png"))
        made.append("FigS2_decision_curve_FROM_V8 (copied; rerun V8.2 for TIFF)")
        print("copied decision curve PNG")


for fn in (fig1_framework, fig2_benchmark, fig3_sensitivity, fig4_real, fig5_manhattan,
           fig6_prediction_pitfalls, fig7_dca):
    try:
        fn()
    except Exception as e:
        print("ERROR in %s: %s" % (fn.__name__, e))
print("\nDone:", made, "| folder:", OUT)
