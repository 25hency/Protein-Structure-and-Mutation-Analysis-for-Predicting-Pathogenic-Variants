"""
Protein Language Model Embeddings (Layer 1 of Multimodal Architecture)
==============================================================================
Extracts deep evolutionary and structural representations from the ESM-2 transformer
for all wild-type and mutant sequence states in the dataset.
Model: facebook/esm2_t12_35M_UR50D (35 million parameters, 12 layers).
Output: Dictionary of tensors saved to `esm2_embeddings.pt`.
"""

import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, EsmModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "data_set", "processed")
IN_CSV   = os.path.join(PROC_DIR, "clinvar_validated.csv")
OUT_PT   = os.path.join(PROC_DIR, "esm2_embeddings.pt")

# Model configurations
MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
BATCH_SIZE = 16  # Moderate batch size to balance VRAM of different sequences
MAX_LEN    = 1022  # Max sequence length for typical transformer context without OOM

def prepare_sequences(df):
    """
    Creates (WT_Sequence, MT_Sequence) pairs for each mutation.
    """
    records = []
    
    for idx, row in df.iterrows():
        prot_id = row["protein_id"]
        mut     = row["mutation"]
        wt_aa   = row["wild_type"]
        pos     = int(row["position"])
        mt_aa   = row["mutant"]
        seq     = row["sequence"]
        
        # 1-indexed to 0-indexed
        pos0 = pos - 1
        
        # Guard rails
        if pos0 < 0 or pos0 >= len(seq):
            continue
        if seq[pos0] != wt_aa:
            continue
            
        # Construct mutant sequence
        mt_seq = seq[:pos0] + mt_aa + seq[pos0+1:]
        
        # Truncate sequences that are too long to avoid VRAM explosion
        # If position is near the start, keep start
        if len(seq) > MAX_LEN:
            if pos0 < MAX_LEN // 2:
                seq = seq[:MAX_LEN]
                mt_seq = mt_seq[:MAX_LEN]
                extract_pos = pos0
            elif pos0 > len(seq) - (MAX_LEN // 2):
                seq = seq[-MAX_LEN:]
                mt_seq = mt_seq[-MAX_LEN:]
                extract_pos = pos0 - (len(row["sequence"]) - MAX_LEN)
            else:
                start = pos0 - (MAX_LEN // 2)
                seq = seq[start:start+MAX_LEN]
                mt_seq = mt_seq[start:start+MAX_LEN]
                extract_pos = MAX_LEN // 2
        else:
            extract_pos = pos0
            
        records.append({
            "key": (prot_id, mut),
            "wt_seq": seq,
            "mt_seq": mt_seq,
            "extract_pos": extract_pos
        })
        
    return records


def main():
    print("\n" + "=" * 70)
    print("  Protein Language Model (ESM-2) Embeddings")
    print("=" * 70)
    
    # 1. Load Data
    print(f"  Loading validated mutations from {IN_CSV}...")
    df = pd.read_csv(IN_CSV)
    print(f"  Valid rows: {len(df)}")
    
    # 2. Prepare Sequences
    print(f"  Preparing WT and MT sequence pairs...")
    records = prepare_sequences(df)
    print(f"  Prepared {len(records)} mutation sequence pairs.")
    
    # Sort records by sequence length to optimize batching (minimize padding)
    records.sort(key=lambda x: len(x["wt_seq"]))
    
    # 3. Load ESM-2 Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Loading {MODEL_NAME} onto {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = EsmModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    
    # 4. Extract Embeddings in Batches
    print(f"\n  Extracting representation embeddings (Batch Size {BATCH_SIZE})...")
    
    # Check for existing partial results
    if os.path.exists(OUT_PT):
        print(f"  Loading existing checkpoint from {OUT_PT}...")
        embeddings_dict = torch.load(OUT_PT, weights_only=False)
        print(f"  Found {len(embeddings_dict)} existing embeddings. Resuming...")
    else:
        embeddings_dict = {}
    
    # Filter records to skip ones we already have
    initial_count = len(records)
    records = [r for r in records if r["key"] not in embeddings_dict]
    print(f"  Remaining records to process: {len(records)} (skipped {initial_count - len(records)})")
    
    with torch.no_grad():
        for i in tqdm(range(0, len(records), BATCH_SIZE), desc="Processing Batches"):
            batch_records = records[i:i+BATCH_SIZE]
            
            wt_seqs = [r["wt_seq"] for r in batch_records]
            mt_seqs = [r["mt_seq"] for r in batch_records]
            positions = [r["extract_pos"] for r in batch_records]
            keys = [r["key"] for r in batch_records]
            
            # Tokenize WT and MT
            wt_tokens = tokenizer(wt_seqs, return_tensors="pt", padding=True, truncation=True)
            mt_tokens = tokenizer(mt_seqs, return_tensors="pt", padding=True, truncation=True)
            
            wt_tokens = {k: v.to(device) for k, v in wt_tokens.items()}
            mt_tokens = {k: v.to(device) for k, v in mt_tokens.items()}
            
            # Forward pass
            wt_outputs = model(**wt_tokens)
            mt_outputs = model(**mt_tokens)
            
            # Extract last hidden states
            wt_hidden = wt_outputs.last_hidden_state  # [B, SeqLen, Dim]
            mt_hidden = mt_outputs.last_hidden_state
            
            # Extract only the mutated position
            for b in range(len(batch_records)):
                pos = positions[b]
                # +1 because HuggingFace tokenizers prepend a <cls> token (index 0)
                tok_pos = pos + 1
                
                # Slicing out the exact position vector
                wt_vec = wt_hidden[b, tok_pos, :].cpu()
                mt_vec = mt_hidden[b, tok_pos, :].cpu()
                diff_vec = mt_vec - wt_vec
                
                # Convert to Half precision (FP16) to save disk space
                embeddings_dict[keys[b]] = {
                    "wt": wt_vec.half().clone(),
                    "mt": mt_vec.half().clone(),
                    "diff": diff_vec.half().clone()
                }
            
            # Incremental Save every 100 batches
            if (i // BATCH_SIZE + 1) % 100 == 0:
                torch.save(embeddings_dict, OUT_PT)
                # print(f"  Checkpoint saved ({len(embeddings_dict)} keys)")

    # 5. Save dict to disk
    print(f"\n  Saving {len(embeddings_dict)} embeddings to {OUT_PT}...")
    torch.save(embeddings_dict, OUT_PT)
    
    # Print tensor shape details
    sample_key = list(embeddings_dict.keys())[0]
    sample_dim = embeddings_dict[sample_key]["wt"].shape[0]
    print(f"  Embedding dimensionality from ESM-2: {sample_dim}")
    print(f"  Total file size (approx): {os.path.getsize(OUT_PT) / (1024*1024):.1f} MB")

if __name__ == "__main__":
    main()
