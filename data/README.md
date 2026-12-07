# Data

The genotype data are **not** included in this repository. They are available under
controlled access from the European Genome-phenome Archive (EGA) after approval by the
WTCCC Data Access Committee:

| Role     | EGA dataset      | Description                                              |
|----------|------------------|----------------------------------------------------------|
| Cases    | EGAD00000000010  | WTCCC1 project, ankylosing spondylitis samples           |
| Controls | EGAD00000000014  | WTCCC1 project, 1958 British Birth Cohort                |

Samples were genotyped on a custom Illumina Infinium array of about 15,000 mainly
nonsynonymous SNPs plus MHC tag SNPs (WTCCC & TASC, *Nat Genet* 2007;39:1329-37).

## Expected input

`data/snp_dataset_qc_clean.csv`: one row per individual, one column per SNP (rsID as the
column name, allele counts 0/1/2, empty for missing) and a column `y` (1 = case, 0 = control).

In the paper, samples and SNPs listed in the WTCCC exclusion files were removed from both
datasets, and controls were sampled at random to equal the 942 remaining cases
(1,884 individuals, 12,419 SNPs).

`data/snp_annotation.csv` (columns `SNP, CHR, POS, GENES, FUNCTION`, GRCh38) is created by
`scripts/01_annotate_snps.py` from NCBI dbSNP.

Do not commit these files: `.gitignore` excludes everything in this folder except this README.
