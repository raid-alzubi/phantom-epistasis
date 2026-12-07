#!/usr/bin/env bash
# Reproduce every analysis in the paper, in order, with the settings used.
#   bash run_all.sh                 (from the repository root)
# Inputs : data/snp_dataset_qc_clean.csv  (see data/README.md)
# Outputs: outputs/<analysis>/ , outputs/figures/ , logs/
set -euo pipefail
RAW=${RAW:-data/snp_dataset_qc_clean.csv}
ANN=${ANN:-data/snp_annotation.csv}
CLEAN=${CLEAN:-data/snp_dataset_autosomal_clean.csv}
O=${OUT:-outputs}
mkdir -p "$O" logs
run() { local log=$1; shift; echo ">>> $log"; "$@" 2>&1 | tee "logs/$log.log"; }

# 1. Annotation (skipped if the file exists) and QC
[ -f "$ANN" ] || run 01_annotate env AS_DATA="$RAW" AS_ANN="$ANN" python scripts/01_annotate_snps.py
run 02_qc env AS_DATA="$RAW" AS_ANN="$ANN" AS_CLEAN="$CLEAN" QC_OUT="$O/qc" python scripts/02_qc.py

# 2. Analyses of the AS data
run 03_hlab27_erap1   env AS_DATA="$CLEAN" AS_OUT="$O/as_v6_outputs" python scripts/03_hlab27_erap1.py
run 04_prediction     env AS_DATA="$CLEAN" AS_OUT="$O/as_v7_outputs" python scripts/04_prediction_benchmark.py
run 05_association    env AS_DATA="$CLEAN" AS_ANN="$ANN" AS_OUT="$O/as_v8_1_outputs" python scripts/05_association_insights.py
run 06_pitfalls       env AS_DATA="$CLEAN" AS_DATA_RAW="$RAW" AS_OUT="$O/pitfalls_outputs" python scripts/06_pitfalls_ablation.py

# 3. Simulations
run 07_sim_synthetic  env SIM_REPS=50 SIM_OUT="$O/sim_bench_outputs" python scripts/07_sim_synthetic.py
run 08_sim_sens       env BENCH_MODE=sens SENS_REPS=30 SIM_OUT="$O/sim_bench_v2_outputs" python scripts/08_sim_semi_sensitivity.py
run 08_sim_semi       env BENCH_MODE=semi SIM_REPS=50 SIM_GROUP_CAP=20 AS_DATA="$CLEAN" AS_ANN="$ANN" \
                          SIM_OUT="$O/sim_semi_capped" python scripts/08_sim_semi_sensitivity.py

# 4. Interaction methods on the AS data (plain top-200 and region-capped)
run 09_real_plain     env AS_DATA="$CLEAN" AS_ANN="$ANN" AS_OUT="$O/real_methods_outputs" python scripts/09_real_data_methods.py
run 09_real_capped    env AS_DATA="$CLEAN" AS_ANN="$ANN" AS_GROUP_CAP=20 AS_OUT="$O/real_methods_capped" python scripts/09_real_data_methods.py

# 5. Figures
run 10_figures env FIG_OUT="$O/figures" SIM_V1="$O/sim_bench_outputs" SIM_SENS="$O/sim_bench_v2_outputs" \
    SIM_SEMI="$O/sim_semi_capped" REAL="$O/real_methods_outputs" REAL_CAP="$O/real_methods_capped" \
    V8="$O/as_v8_1_outputs" V7="$O/as_v7_outputs" PITFALLS="$O/pitfalls_outputs" python scripts/10_make_figures.py

# 6. Revision analyses (reviewer report)
run 11_semi_factorial env AS_DATA="$CLEAN" AS_ANN="$ANN" SEMI_OUT="$O/semi_factorial" python scripts/11_semi_factorial.py
run 12_calibration    env AS_DATA="$CLEAN" AS_ANN="$ANN" NULL_OUT="$O/calibration" python scripts/12_calibration.py
run 13_real_conditioning env AS_DATA="$CLEAN" AS_ANN="$ANN" REAL_OUT="$O/real_conditioning" python scripts/13_real_conditioning.py
if [ -n "${PLINK:-}" ]; then
  run 14_plink env AS_DATA="$CLEAN" AS_ANN="$ANN" PLINK_OUT="$O/plink_comparator" PLINK="$PLINK" python scripts/14_plink_comparator.py
fi
echo "Revision analyses done."
echo "Done. Results in $O/, logs in logs/"
