"""
Sequence Retrieval from UniProt
=======================================
Retrieves the full amino acid sequence for every unique protein
in the cleaned ClinVar dataset.

Strategy:
  1. Parse the LOCAL SwissProt FASTA  (data_set/dataset/uniprot/uniprot_sprot.fasta)
     to build an accession -> sequence dictionary.
  2. For any protein IDs not found locally, fall back to the
     UniProt REST API (https://rest.uniprot.org).
  3. Save results:
       - data_set/processed/uniprot_sequences.fasta   (all sequences)
       - data_set/processed/uniprot_sequences.csv      (protein_id, sequence, length)
       - data_set/processed/clinvar_with_seq.csv        (mutations + sequence)

Input  : data_set/processed/clinvar_clean.csv
         data_set/dataset/uniprot/uniprot_sprot.fasta
Output : data_set/processed/uniprot_sequences.fasta
         data_set/processed/uniprot_sequences.csv
         data_set/processed/clinvar_with_seq.csv
"""

import os
import re
import sys
import time
import pandas as pd

# Optional: requests is only needed for API fallback
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

# ---------------------------------------------------------------
# 0.  Paths
# ---------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CLEAN_CSV  = os.path.join(BASE_DIR, "data_set", "processed", "clinvar_clean.csv")
FASTA_PATH = os.path.join(BASE_DIR, "data_set", "dataset", "uniprot", "uniprot_sprot.fasta")
OUT_DIR    = os.path.join(BASE_DIR, "data_set", "processed")

OUT_FASTA  = os.path.join(OUT_DIR, "uniprot_sequences.fasta")
OUT_SEQ_CSV = os.path.join(OUT_DIR, "uniprot_sequences.csv")
OUT_MERGED = os.path.join(OUT_DIR, "clinvar_with_seq.csv")

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------
# 1.  Load cleaned mutation dataset and get unique protein IDs
# ---------------------------------------------------------------
print("=" * 60)
print(".1 - Loading cleaned ClinVar dataset")
print("=" * 60)

df = pd.read_csv(CLEAN_CSV)
protein_ids = set(df["protein_id"].unique())
print(f"  Total mutations     : {len(df):,}")
print(f"  Unique protein IDs  : {len(protein_ids):,}\n")

# ---------------------------------------------------------------
# 2.  Parse the local SwissProt FASTA file
# ---------------------------------------------------------------
print("=" * 60)
print(".2 - Parsing local SwissProt FASTA")
print("=" * 60)
print(f"  File: {FASTA_PATH}")
print(f"  Size: {os.path.getsize(FASTA_PATH) / 1e6:.1f} MB")

# We only need to index sequences whose accession is in our protein_ids set.
# The FASTA header format is:  >sp|ACCESSION|ENTRY_NAME Description
# or for TrEMBL:               >tr|ACCESSION|ENTRY_NAME Description

seq_dict = {}          # accession -> sequence
header_re = re.compile(r"^>(?:sp|tr)\|([A-Za-z0-9]+)\|")

current_acc = None
current_seq_parts = []

line_count = 0
with open(FASTA_PATH, "r") as f:
    for line in f:
        line_count += 1
        line = line.rstrip()

        if line.startswith(">"):
            # Save previous entry if it was one we needed
            if current_acc is not None and current_acc in protein_ids:
                seq_dict[current_acc] = "".join(current_seq_parts)

            # Parse new header
            m = header_re.match(line)
            if m:
                current_acc = m.group(1)
            else:
                current_acc = None
            current_seq_parts = []
        else:
            if current_acc is not None and current_acc in protein_ids:
                current_seq_parts.append(line)

    # Don't forget the last entry
    if current_acc is not None and current_acc in protein_ids:
        seq_dict[current_acc] = "".join(current_seq_parts)

found_local = len(seq_dict)
missing_ids = protein_ids - set(seq_dict.keys())

print(f"  Scanned {line_count:,} lines")
print(f"  Found locally       : {found_local:,} / {len(protein_ids):,}")
print(f"  Missing (need API)  : {len(missing_ids):,}\n")

# ---------------------------------------------------------------
# 3.  Fetch missing sequences from UniProt REST API
# ---------------------------------------------------------------
if missing_ids:
    print("=" * 60)
    print(".3 - Fetching missing sequences from UniProt API")
    print("=" * 60)

    if not HAS_REQUESTS:
        print("  WARNING: 'requests' library not installed.")
        print("  Installing requests...")
        os.system(f"{sys.executable} -m pip install requests --quiet")
        import requests

    UNIPROT_API = "https://rest.uniprot.org/uniprotkb/{accession}.fasta"
    HEADERS = {"User-Agent": "ProteinProject/1.0 (mutation pipeline)"}

    fetched = 0
    failed = []
    total_missing = len(missing_ids)

    for i, acc in enumerate(sorted(missing_ids), 1):
        url = UNIPROT_API.format(accession=acc)
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            if resp.status_code == 200 and resp.text.startswith(">"):
                # Parse the FASTA response
                lines = resp.text.strip().split("\n")
                seq = "".join(l for l in lines[1:] if not l.startswith(">"))
                if seq:
                    seq_dict[acc] = seq
                    fetched += 1
                else:
                    failed.append(acc)
            else:
                failed.append(acc)
        except Exception as e:
            failed.append(acc)

        # Progress update every 50 proteins
        if i % 50 == 0 or i == total_missing:
            print(f"  Progress: {i}/{total_missing}  |  fetched: {fetched}  |  failed: {len(failed)}")

        # Rate limiting: max ~3 requests per second
        time.sleep(0.35)

    print(f"\n  API fetch complete:")
    print(f"    Fetched : {fetched}")
    print(f"    Failed  : {len(failed)}")
    if failed:
        print(f"    Failed IDs: {failed[:20]}{'...' if len(failed) > 20 else ''}\n")
else:
    print("=" * 60)
    print(".3 - No API calls needed (all sequences found locally)")
    print("=" * 60)
    failed = []

# ---------------------------------------------------------------
# 4.  Sequence statistics
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print(".4 - Sequence statistics")
print("=" * 60)

total_seqs = len(seq_dict)
lengths = [len(s) for s in seq_dict.values()]

if lengths:
    avg_len = sum(lengths) / len(lengths)
    min_len = min(lengths)
    max_len = max(lengths)
    print(f"  Total sequences retrieved : {total_seqs:,}")
    print(f"  Average sequence length   : {avg_len:.0f} residues")
    print(f"  Min sequence length       : {min_len}")
    print(f"  Max sequence length       : {max_len}")
else:
    print("  ERROR: No sequences retrieved!")

# Proteins with no sequence
no_seq_ids = protein_ids - set(seq_dict.keys())
print(f"  Proteins with no sequence : {len(no_seq_ids):,}")

# ---------------------------------------------------------------
# 5.  Save sequences as FASTA
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print(".5 - Saving FASTA file")
print("=" * 60)

with open(OUT_FASTA, "w") as f:
    for acc in sorted(seq_dict.keys()):
        seq = seq_dict[acc]
        f.write(f">{acc}\n")
        # Write sequence in 60-character lines (standard FASTA)
        for i in range(0, len(seq), 60):
            f.write(seq[i:i+60] + "\n")

print(f"  Saved: {OUT_FASTA}")
print(f"  Entries: {total_seqs:,}")

# ---------------------------------------------------------------
# 6.  Save sequences as CSV  (protein_id, sequence, length)
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print(".6 - Saving sequence CSV")
print("=" * 60)

seq_rows = []
for acc in sorted(seq_dict.keys()):
    seq = seq_dict[acc]
    seq_rows.append({"protein_id": acc, "sequence": seq, "seq_length": len(seq)})

seq_df = pd.DataFrame(seq_rows)
seq_df.to_csv(OUT_SEQ_CSV, index=False)
print(f"  Saved: {OUT_SEQ_CSV}")
print(f"  Shape: {seq_df.shape}")

# ---------------------------------------------------------------
# 7.  Merge sequences with mutation dataset
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print(".7 - Merging sequences with mutation dataset")
print("=" * 60)

merged = df.merge(seq_df[["protein_id", "sequence", "seq_length"]], on="protein_id", how="left")

has_seq = merged["sequence"].notna().sum()
no_seq  = merged["sequence"].isna().sum()

print(f"  Mutations with sequence    : {has_seq:,}")
print(f"  Mutations without sequence : {no_seq:,}")

# Drop mutations without sequences (cannot validate or use them)
if no_seq > 0:
    print(f"  Dropping {no_seq:,} mutations without sequences...")
    merged = merged.dropna(subset=["sequence"]).reset_index(drop=True)

merged.to_csv(OUT_MERGED, index=False)
print(f"  Saved: {OUT_MERGED}")
print(f"  Shape: {merged.shape}")

# ---------------------------------------------------------------
# 8.  Summary
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print(".8 - Complete")
print("=" * 60)

print(f"""
  Sequence retrieval summary:
    Unique proteins requested  : {len(protein_ids):,}
    Sequences found (local)    : {found_local:,}
    Sequences found (API)      : {total_seqs - found_local:,}
    Sequences missing          : {len(no_seq_ids):,}

  Output files:
    {OUT_FASTA}
    {OUT_SEQ_CSV}
    {OUT_MERGED}

  Final merged dataset:
    Mutations : {len(merged):,}
    Columns   : {list(merged.columns)}

  Sample row:
    protein_id : {merged.iloc[0]['protein_id']}
    gene       : {merged.iloc[0]['gene']}
    mutation   : {merged.iloc[0]['mutation']}
    wild_type  : {merged.iloc[0]['wild_type']}
    position   : {merged.iloc[0]['position']}
    mutant     : {merged.iloc[0]['mutant']}
    label      : {merged.iloc[0]['label']}
    seq_length : {merged.iloc[0]['seq_length']}
    sequence   : {str(merged.iloc[0]['sequence'])[:60]}...

  This dataset is ready for Mutation Validation.
""")
