"""
Raw Variant Dataset Preparation (ClinVar Data Layer)
============================================================
Converts the raw ClinVar missense mutation file into a clean,
standardised dataset for the mutation-prediction pipeline.

Input  : data_set/dataset/clinvar/CVApril23_missense.csv
Output : data_set/processed/clinvar_clean.csv
"""

import os
import re
import pandas as pd

# ──────────────────────────────────────────────
# 0.  Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "data_set", "dataset", "clinvar", "CVApril23_missense.csv")
OUT_DIR  = os.path.join(BASE_DIR, "data_set", "processed")
OUT_PATH = os.path.join(OUT_DIR, "clinvar_clean.csv")

os.makedirs(OUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# 1.  Load raw dataset
# ──────────────────────────────────────────────
print("=" * 60)
print("Loading raw ClinVar dataset")
print("=" * 60)
df = pd.read_csv(RAW_PATH, sep=";")
print(f"  Loaded {len(df):,} rows  |  {df.shape[1]} columns")
print(f"  Columns: {list(df.columns)}\n")

# ──────────────────────────────────────────────
# 2.  Inspect the dataset structure
# ──────────────────────────────────────────────
print("=" * 60)
print("Inspecting dataset structure")
print("=" * 60)
print(f"\n  Missing values per column:")
print(df.isnull().sum().to_string())
print(f"\n  Clinical significance value counts:")
print(df["Clinical significance"].value_counts().to_string())
print(f"\n  Sample variation values: {df['variation'].head(10).tolist()}")
print(f"  Sample Uniprot/AF_v4 values: {df['Uniprot/AF_v4'].head(5).tolist()}\n")

# ──────────────────────────────────────────────
# 3.  Extract protein_id from the AlphaFold PDB filename
#     Format: AF-<UNIPROT_ID>-F<N>-model_v4.pdb
# ──────────────────────────────────────────────
print("=" * 60)
print("Extracting UniProt protein ID")
print("=" * 60)

def extract_uniprot_id(af_string):
    """Extract UniProt accession from AlphaFold filename like AF-A6NHR9-F1-model_v4.pdb"""
    if pd.isna(af_string):
        return None
    match = re.match(r"AF-([A-Za-z0-9]+)-F\d+-model_v4\.pdb", str(af_string))
    return match.group(1) if match else None

df["protein_id"] = df["Uniprot/AF_v4"].apply(extract_uniprot_id)
missing_pid = df["protein_id"].isna().sum()
print(f"  Extracted protein_id for {len(df) - missing_pid:,} rows")
print(f"  Missing protein_id: {missing_pid:,}")

# Drop rows where protein_id could not be extracted
before = len(df)
df = df.dropna(subset=["protein_id"])
print(f"  Dropped {before - len(df):,} rows with missing protein_id\n")

# ──────────────────────────────────────────────
# 4.  Rename / keep relevant columns
# ──────────────────────────────────────────────
df = df.rename(columns={
    "Gene": "gene",
    "variation": "mutation",
    "Clinical significance": "clinical_significance",
})

# ──────────────────────────────────────────────
# 5.  Parse mutation notation -> wild_type, position, mutant
#     Expected format: single-letter code, e.g. R273H
# ──────────────────────────────────────────────
print("=" * 60)
print("/5  - Parsing mutation components")
print("=" * 60)

# Use vectorized str.extract for efficient parsing
extracted = df["mutation"].str.strip().str.extract(
    r"^([A-Za-z])(\d+)([A-Za-z])$", expand=True
)
extracted.columns = ["wild_type", "position", "mutant"]

df["wild_type"] = extracted["wild_type"].str.upper()
df["position"]  = extracted["position"]
df["mutant"]    = extracted["mutant"].str.upper()

unparsed = df["wild_type"].isna().sum()
print(f"  Successfully parsed: {len(df) - unparsed:,}")
print(f"  Could not parse (non-standard format): {unparsed:,}")

# Drop rows that did not parse (non-missense format like insertions/deletions)
before = len(df)
df = df.dropna(subset=["wild_type", "position", "mutant"])
df["position"] = df["position"].astype(int)
print(f"  Dropped {before - len(df):,} rows with unparsable mutations\n")

# ──────────────────────────────────────────────
# 6.  Amino acid validity check
# ──────────────────────────────────────────────
print("=" * 60)
print("Amino acid validity check")
print("=" * 60)

VALID_AA = set("ARNDCQEGHILKMFPSTWYV")

mask_valid = df["wild_type"].isin(VALID_AA) & df["mutant"].isin(VALID_AA)
invalid_count = (~mask_valid).sum()
print(f"  Valid residues: {mask_valid.sum():,}")
print(f"  Invalid residues (B, Z, X, U, * etc.): {invalid_count:,}")

before = len(df)
df = df[mask_valid].copy()
print(f"  Dropped {before - len(df):,} rows with invalid amino acids\n")

# ──────────────────────────────────────────────
# 7.  Remove non-missense variants
#     After regex parsing only true single-residue substitutions survive,
#     but we also exclude synonymous (wild_type == mutant).
# ──────────────────────────────────────────────
print("=" * 60)
print("Removing non-missense variants")
print("=" * 60)

before = len(df)
df = df[df["wild_type"] != df["mutant"]].copy()
print(f"  Removed {before - len(df):,} synonymous / non-missense entries")
print(f"  Remaining: {len(df):,}\n")

# ──────────────────────────────────────────────
# 8.  Normalize clinical labels -> binary (1 = pathogenic, 0 = benign)
# ──────────────────────────────────────────────
print("=" * 60)
print("Normalizing clinical labels")
print("=" * 60)

# Lowercase for easier matching
df["clin_lower"] = df["clinical_significance"].str.strip().str.lower()

# Map labels
PATHOGENIC_LABELS = {
    "pathogenic",
    "likely pathogenic",
    "pathogenic/likely pathogenic",
}
BENIGN_LABELS = {
    "benign",
    "likely benign",
    "benign/likely benign",
}

def map_label(val):
    if val in PATHOGENIC_LABELS:
        return 1
    elif val in BENIGN_LABELS:
        return 0
    else:
        return None  # uncertain / conflicting / not provided

df["label"] = df["clin_lower"].apply(map_label)

unmapped = df["label"].isna().sum()
print(f"  Pathogenic (1): {(df['label'] == 1).sum():,}")
print(f"  Benign     (0): {(df['label'] == 0).sum():,}")
print(f"  Removed (uncertain / conflicting / other): {unmapped:,}")

before = len(df)
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)
print(f"  Dropped {before - len(df):,} rows with unreliable labels")
print(f"  Remaining: {len(df):,}\n")

# ──────────────────────────────────────────────
# 9.  Remove duplicate mutations
#     Duplicates defined by (protein_id, position, wild_type, mutant)
# ──────────────────────────────────────────────
print("=" * 60)
print("Removing duplicate mutations")
print("=" * 60)

before = len(df)
df = df.drop_duplicates(subset=["protein_id", "position", "wild_type", "mutant"])
print(f"  Removed {before - len(df):,} duplicates")
print(f"  Remaining: {len(df):,}\n")

# ──────────────────────────────────────────────
# 10. Basic dataset statistics
# ──────────────────────────────────────────────
print("=" * 60)
print("Dataset statistics after cleaning")
print("=" * 60)

total     = len(df)
benign    = (df["label"] == 0).sum()
pathogenic = (df["label"] == 1).sum()
unique_proteins = df["protein_id"].nunique()
unique_genes    = df["gene"].nunique()

print(f"  Total variants   : {total:,}")
print(f"  Benign  (label=0): {benign:,}")
print(f"  Pathogenic (label=1): {pathogenic:,}")
print(f"  Unique proteins  : {unique_proteins:,}")
print(f"  Unique genes     : {unique_genes:,}")
print(f"  Class ratio (Path/Ben): {pathogenic/benign:.3f}\n")

# ──────────────────────────────────────────────
# 11. Save the clean dataset
# ──────────────────────────────────────────────
print("=" * 60)
print("Saving clean dataset")
print("=" * 60)

# Select and order only the standardized fields
clean_df = df[["protein_id", "gene", "mutation", "wild_type", "position", "mutant", "label"]].copy()
clean_df = clean_df.reset_index(drop=True)

clean_df.to_csv(OUT_PATH, index=False)
print(f"  Saved to: {OUT_PATH}")
print(f"  Shape   : {clean_df.shape}")
print(f"\n  Sample rows:")
print(clean_df.head(10).to_string(index=False))

# ──────────────────────────────────────────────
# 12. Summary
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("Complete DONE")
print("=" * 60)
print(f"""
  Clean mutation dataset saved with standardized fields:
    protein_id   - UniProt accession
    gene         - Gene symbol
    mutation     - Mutation notation (e.g. R273H)
    wild_type    - Original amino acid
    position     - Residue index
    mutant       - Substituted amino acid
    label        - 1 (pathogenic) / 0 (benign)

  This dataset is ready for Sequence Retrieval from UniProt.
""")
