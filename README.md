# phantom-epistasis

Code for **"Phantom epistasis in machine-learning interaction discovery: a benchmark of *cis*-exclusion safeguards in the MHC"** (Raid Alzubi, submitted to *BMC Bioinformatics*).

When an untyped variant with a large effect (for example HLA-B27) sits in long-range linkage disequilibrium, two SNPs that each tag it imperfectly can fit better jointly than additively. Interaction-discovery methods, including machine-learning and SHAP interaction scores, then report "epistasis" that has no biological meaning. This repository contains:

- **`phantomepi`**, a small Python package with the pieces used in the benchmark: LD-graph regions built from genotypes, distance and inter-chromosomal exclusion rules, region-capped candidate screening, the main-effect-adjusted 4-df and 1-df likelihood-ratio tests (cell-based and individual-level with covariates), conditioning on stepwise signals, tail-accurate bootstrap p-values for selected pairs, the comparator methods (M1, M1b, M2, M4, M5, M5cv, M6), and helpers that write PLINK files and apply the exclusion rules to PLINK BOOST output.
- **The analysis scripts** that produce every table and figure in the paper (see the table below).
- **A synthetic demo dataset** that shows the problem and the safeguard in under a minute, without the controlled-access data.

## Try it in one minute (synthetic data)

```bash
pip install -e ".[full]"
python scripts/00_make_demo_data.py   # writes data/demo_genotypes.csv and data/demo_annotation.csv
python scripts/demo.py
```

Expected output: the standard test without exclusion selects about 118 pairs, about 106 of them inside the MHC-like block (phantom epistasis); the LD-aware scan selects only the planted interaction `snp2_10 x snp11_20`.

## Installation

```bash
git clone https://github.com/<your-account>/phantom-epistasis.git
cd phantom-epistasis
pip install -e ".[full]"      # core + lightgbm, xgboost, matplotlib
pytest -q                     # optional: run the tests
```

The core package needs only `numpy`, `pandas`, `scipy` and `scikit-learn`. Without `lightgbm`, the scripts fall back to scikit-learn's `HistGradientBoostingClassifier`. Without `xgboost`, method M6 (SHAP interaction values) is skipped.

## Quick start: scan your own data

```python
import numpy as np
from phantomepi import ld_aware_scan

# X: allele counts (n_samples x n_snps, no missing values); y: 1 = case, 0 = control
hits = ld_aware_scan(X, y, snp_names=names,
                     n_candidates=200,  # SNPs taken forward by marginal chi-square
                     region_cap=20,     # at most 20 candidates per LD-graph region
                     region_r2=0.05,    # LD-graph edge threshold
                     test="4df",        # "4df" (M3) or "1df" (M3b)
                     alpha=0.05)        # Benjamini-Hochberg FDR
print(hits)                            # SNP_A, SNP_B, region_A, region_B, p, q, selected
```

What `ld_aware_scan` does, step by step:
1. Builds LD-graph regions from the genotypes alone: SNPs are standardised, edges join SNPs with r² > `region_r2`, and each connected component is one region.
2. Ranks SNPs by marginal chi-square and keeps the top `n_candidates`, with at most `region_cap` SNPs from any one region.
3. For every candidate pair, aggregates a 3×3 genotype table. It drops pairs with any cell below 3 and pairs with direct r² ≥ 0.5.
4. Excludes pairs that fall in the same LD region.
5. Tests interaction with a likelihood-ratio test against genotypic main effects (4 df, or 1 df for the product term), using vectorised IRLS on the cell counts.
6. Controls the false discovery rate with Benjamini-Hochberg.

All lower-level functions are in `phantomepi.epi_methods`.

## Reproducing the paper

The genotype data are under controlled access and are **not** included. See [`data/README.md`](data/README.md) for how to obtain them and the expected file format. With `data/snp_dataset_qc_clean.csv` in place:

```bash
bash run_all.sh
```

This runs the scripts below in order, with the settings used in the paper. Results go to `outputs/` and logs to `logs/`. On Google Colab, prefix each shell command with `!`.

| Script | What it does | Paper |
|---|---|---|
| `01_annotate_snps.py` | Chromosome, GRCh38 position, gene and function from NCBI dbSNP | Annotation |
| `02_qc.py` | HWE in controls (χ², 1 df, p < 1e-6), differential missingness (z-test, p < 1e-5), removal of non-autosomal/unmapped SNPs | QC table |
| `03_hlab27_erap1.py` | Population-structure checks, HLA-B27 proxies, ERAP1 positive control, B27 × SNP scan | HLA-B27/ERAP1 results |
| `04_prediction_benchmark.py` | Nested CV (2 × 5 outer, 3 inner), tuned L1-LR/LightGBM/RF, ensembles, corrected resampled t-test | Prediction table, Fig. 6A |
| `05_association_insights.py` | Single-SNP association (+10 PCs), known AS loci, MHC stepwise conditional analysis, liability-scale variance, SHAP, clinical utility, decision curves | Association/MHC/variance/clinical tables, Figs 5 and 7 |
| `06_pitfalls_ablation.py` | Protocols P0-P6 (leaky selection, permuted labels, untuned baselines, no QC) | Pitfalls table, Fig. 6B |
| `07_sim_synthetic.py` | Synthetic benchmark, scenarios S0-S2, six methods | Synthetic table, Fig. 2A |
| `08_sim_semi_sensitivity.py` | `BENCH_MODE=sens`: sample size × effect × untyped variant grid; `BENCH_MODE=semi`: semi-synthetic benchmark on the observed genotypes | Fig. 3, semi-synthetic table, Fig. 2B |
| `09_real_data_methods.py` | All interaction methods on the AS data, with pairs classified afterwards by true position (MHC-MHC / cis / trans) | Real-data table, Fig. 4 |
| `10_make_figures.py` | Figures 1-6 (TIFF 300 dpi, PDF, PNG) | Figs 1-6 |
| `11_semi_factorial.py` | Revision: method x filter factorial on real genotypes (LD graph recomputed after removing the causal SNP; distance and trans-only baselines), tuned/corrected comparators, covariate-adjusted individual-level test (M7), power decomposition, interaction forms and effect sizes | Revision |
| `12_calibration.py` | Revision: 1,000+ null replicates, FWER with exact CIs, cell-count thresholds, bootstrap vs asymptotic p-values, characterisation of false selections | Revision |
| `13_real_conditioning.py` | Revision: AS data filter x method; do MHC-MHC interactions vanish after conditioning on MHC signals?; ERAP1 x MHC; covariate-adjusted trans scan; zero-missingness sensitivity | Revision |
| `14_plink_comparator.py` | PLINK 1.9 `--epistasis` and `--fast-epistasis boost` on the same candidate sets, with concordance against our 4-df / 1-df tests (needs the PLINK binary) | Revision |
| `15_null_screening.py` | Null replicates with chi2-screened, random, split-sample and half-sample candidates; tail-accurate bootstrap p-values (1e5 draws) for every false selection | Results |
| `16_semi_factorial_v2.py` | Semi-synthetic factorial benchmark, 100 replicates: one power definition, AUPRC on identical eligible pairs with bootstrap CIs and paired differences, cell-10 variants, optional exhaustive inter-chromosomal arm (PLINK) | Results |
| `17_exhaustive_trans_as.py` | Screening-free PLINK BOOST scan of all inter-chromosomal pairs in the AS data | Results |
| `00_add_sex_column.py` | Adds sex from EGA sample metadata to an analysis CSV that has an IID column; scripts 05 and 13 then adjust for sex | Data |
| `00_make_demo_data.py`, `demo.py` | Synthetic demo data with an untyped MHC-like haplotype and one true interaction; one-minute demonstration | Demo |
| `18_data_integrity.py` | Fisher's exact test for differential missingness, sample call rates, X-chromosome coding, interaction results with pairwise deletion of missing calls | Review checks |
| `19_exact_tail.py` | Tail-accurate bootstrap p-values (5e5 draws) for every false selection of script 15, and FWER recomputed with them | Review checks |
| `20_runtime.py` | Runtime and peak memory of each pipeline step on the AS data | Review checks |

Every script reads its settings from environment variables, which are documented in each script's header. Scripts 11 and 12 run replicates in parallel on all CPU cores (`SEMI_JOBS`, `NULL_JOBS`). `AS_SMOKE=1` gives a fast test run where it is supported.

### Notes on reproducibility

- Random seeds are fixed in every script: 42 for the data analyses, and fixed per-replicate seeds in the simulations.
- After `02_qc.py`, the analysis scripts also drop SNPs with missingness > 0.20 or MAF < 0.01 when they load the data. In the paper this left 10,042 autosomal SNPs.
- Missing genotypes are imputed with the per-SNP median.
- The simulations (50 replicates per scenario) are the slowest step; reduce `SIM_REPS`/`SENS_REPS` for a quick check.

Google Colab: `notebooks/colab_quick.ipynb` runs scripts 18-20; `notebooks/colab_review2.ipynb` runs scripts 12-17 with all outputs written to Google Drive.

## Repository layout

```
src/phantomepi/      package: epi_methods.py (all methods), api.py (ld_aware_scan),
                     indiv.py (covariate-adjusted tests, conditioning, filters, bootstrap)
scripts/             analysis pipeline, numbered in run order
tests/               unit tests for the package
data/                place the (controlled-access) input files here; not tracked
run_all.sh           full reproduction
```

## Citation

If you use this code, please cite the article (see `CITATION.cff`).

## License

MIT. See [`LICENSE`](LICENSE).
