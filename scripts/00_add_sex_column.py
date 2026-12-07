# ================================================================
# 00_add_sex_column.py : add sex from the EGA sample metadata to an analysis CSV
#
# The analysis CSV must contain a sample identifier column (IID) next to the SNP
# columns and 'y'. The metadata file must contain the same identifier and a sex
# column (values such as 1/2, M/F or male/female). The output keeps the IID column
# and adds 'sex'; all scripts ignore IID and use 'sex' as a covariate when present.
#
#   !python scripts/00_add_sex_column.py data/as_all_controls.csv metadata.tsv IID sex \
#        data/as_all_controls_sex.csv
# ================================================================
import sys
import pandas as pd

csv, meta, id_col, sex_col, out = sys.argv[1:6]
df = pd.read_csv(csv)
sep = "\t" if meta.endswith((".tsv", ".txt")) else ","
m = pd.read_csv(meta, sep=sep, dtype=str)[[id_col, sex_col]].rename(columns={id_col: "IID", sex_col: "sex"})
df["IID"] = df["IID"].astype(str)
df = df.drop(columns=[c for c in ("sex", "Sex", "SEX") if c in df.columns]).merge(m, on="IID", how="left")
print("samples %d | sex missing for %d | values: %s" % (len(df), df.sex.isna().sum(), df.sex.value_counts().to_dict()))
df.to_csv(out, index=False)
print("written", out)
