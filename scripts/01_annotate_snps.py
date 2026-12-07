# ================================================================
# 01_annotate_snps.py : chromosome, GRCh38 position, genes and
# functional class for every SNP column, from NCBI dbSNP (E-utilities
# esummary). Positions are used ONLY to label results; the interaction
# methods never see them.
#
#   python scripts/01_annotate_snps.py
#
# Env: AS_DATA (default data/snp_dataset_qc_clean.csv)
#      AS_ANN  (output, default data/snp_annotation.csv)
#      NCBI_API_KEY (optional; raises the rate limit from 3 to 10 requests/s)
#      NCBI_EMAIL   (optional; recommended by NCBI)
# Output columns: SNP, CHR, POS, GENES, FUNCTION
# ================================================================
import os, time, json, urllib.request, urllib.parse
import pandas as pd

DATA = os.environ.get("AS_DATA", "data/snp_dataset_qc_clean.csv")
OUT = os.environ.get("AS_ANN", "data/snp_annotation.csv")
KEY = os.environ.get("NCBI_API_KEY", "")
EMAIL = os.environ.get("NCBI_EMAIL", "")
URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
BATCH = 200
PAUSE = 0.12 if KEY else 0.40

cols = pd.read_csv(DATA, nrows=0).columns
snps = [c for c in cols if c.lower().startswith("rs")]
print("SNP columns with rsIDs: %d of %d" % (len(snps), len(cols)))


def fetch(ids, tries=4):
    q = {"db": "snp", "id": ",".join(ids), "retmode": "json"}
    if KEY:
        q["api_key"] = KEY
    if EMAIL:
        q["email"] = EMAIL
    req = urllib.request.Request(URL, data=urllib.parse.urlencode(q).encode())
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())["result"]
        except Exception as e:
            print("  retry %d (%s)" % (t + 1, e))
            time.sleep(2 * (t + 1))
    return {}


rows = []
for s in range(0, len(snps), BATCH):
    chunk = snps[s:s + BATCH]
    res = fetch([c[2:] for c in chunk])
    for c in chunk:
        d = res.get(c[2:], {}) or {}
        chrpos = d.get("chrpos", "") or ""
        ch, pos = (chrpos.split(":") + [""])[:2] if chrpos else (d.get("chr", ""), "")
        genes = ";".join(g.get("name", "") for g in d.get("genes", []) or [])
        rows.append({"SNP": c, "CHR": ch, "POS": pos, "GENES": genes, "FUNCTION": d.get("fxn_class", "")})
    print("  %d / %d" % (min(s + BATCH, len(snps)), len(snps)))
    time.sleep(PAUSE)

ann = pd.DataFrame(rows)
ann["POS"] = pd.to_numeric(ann["POS"], errors="coerce")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
ann.to_csv(OUT, index=False)
print("Annotated with position: %d | with gene: %d | saved %s"
      % (ann["POS"].notna().sum(), (ann["GENES"] != "").sum(), OUT))
