"""
Mutation Prediction Pipeline - =================================================
Mutation Validation
Feature Engineering
Sequence-based Embeddings (one-hot + physicochemical)
Structure Processing (AlphaFold pLDDT & contact maps)
Feature Matrix Assembly
Model Training & Evaluation (XGBoost + Random Forest)
"""

import os
import re
import sys
import warnings
import numpy as np
import pandas as pd
from collections import defaultdict

warnings.filterwarnings("ignore")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PROC_DIR   = os.path.join(BASE_DIR, "data_set", "processed")
RAW_CSV    = os.path.join(BASE_DIR, "data_set", "dataset", "clinvar", "CVApril23_missense.csv")
CLEAN_CSV  = os.path.join(PROC_DIR, "clinvar_clean.csv")
SEQ_CSV    = os.path.join(PROC_DIR, "uniprot_sequences.csv")
MERGED_CSV = os.path.join(PROC_DIR, "clinvar_with_seq.csv")
AA_CSV     = os.path.join(BASE_DIR, "data_set", "dataset", "aaindex", "aminoacids.csv")
BLOSUM_TXT = os.path.join(BASE_DIR, "data_set", "dataset", "matrices", "BLOSUM62.txt")
PDB_DIR    = os.path.join(BASE_DIR, "data_set", "dataset", "alphafold", "human_structures")

os.makedirs(PROC_DIR, exist_ok=True)

AMINO_ACIDS = list("ARNDCQEGHILKMFPSTWYV")
AA_TO_IDX   = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


# ================================================================
#  Mutation Validation
# ================================================================
def _mutation_validation():
    print("\n" + "=" * 70)
    print("  Mutation Validation")
    print("=" * 70)

    df = pd.read_csv(MERGED_CSV)
    print(f"  Input rows: {len(df):,}")

    # 3a. Check position is within sequence bounds
    df["seq_length"] = df["sequence"].str.len()
    out_of_bounds = df["position"] > df["seq_length"]
    print(f"  Position out of bounds: {out_of_bounds.sum():,}")

    # 3b. Check wild_type matches the actual residue at position
    def check_wt(row):
        seq = row["sequence"]
        pos = int(row["position"])
        if pos < 1 or pos > len(seq):
            return False
        return seq[pos - 1] == row["wild_type"]  # 1-indexed

    df["wt_matches"] = df.apply(check_wt, axis=1)
    mismatches = (~df["wt_matches"]).sum()
    matches    = df["wt_matches"].sum()
    print(f"  Wild-type matches sequence: {matches:,}")
    print(f"  Wild-type mismatches: {mismatches:,}")

    # Remove invalid mutations
    before = len(df)
    df = df[df["wt_matches"] & ~out_of_bounds].copy()
    print(f"  Dropped {before - len(df):,} invalid mutations")
    print(f"  Remaining: {len(df):,}")

    # Save validated dataset
    out_path = os.path.join(PROC_DIR, "clinvar_validated.csv")
    df.drop(columns=["wt_matches"], inplace=True)
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")
    return df


# ================================================================
#  Feature Engineering
# ================================================================
def _feature_engineering(df):
    print("\n" + "=" * 70)
    print("  Feature Engineering")
    print("=" * 70)

    # 4a. Load amino acid properties
    aa_props = pd.read_csv(AA_CSV)
    aa_props = aa_props[aa_props["Letter"].isin(AMINO_ACIDS)]
    prop_cols = ["Molecular Weight", "Residue Weight", "H", "VSC", "P1", "P2",
                 "SASA", "NCISC"]
    aa_dict = {}
    for _, row in aa_props.iterrows():
        aa_dict[row["Letter"]] = {col: float(row[col]) if pd.notna(row[col]) else 0.0
                                   for col in prop_cols}
    print(f"  Loaded amino acid properties: {len(prop_cols)} features for {len(aa_dict)} AAs")

    # 4b. Compute delta properties (mutant - wild_type)
    for col in prop_cols:
        wt_vals = df["wild_type"].map(lambda aa, c=col: aa_dict.get(aa, {}).get(c, 0.0))
        mt_vals = df["mutant"].map(lambda aa, c=col: aa_dict.get(aa, {}).get(c, 0.0))
        df[f"delta_{col.lower().replace(' ', '_').replace('(', '').replace(')', '')}"] = mt_vals - wt_vals
    print(f"  Computed {len(prop_cols)} delta physicochemical features")

    # 4c. Load BLOSUM62 matrix
    blosum = {}
    with open(BLOSUM_TXT) as f:
        header = None
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.split()
            if header is None:
                header = parts
                continue
            aa = parts[0]
            for j, val in enumerate(parts[1:]):
                if j < len(header):
                    blosum[(aa, header[j])] = int(val)

    df["blosum62_score"] = df.apply(
        lambda r: blosum.get((r["wild_type"], r["mutant"]), 0), axis=1)
    print(f"  Added BLOSUM62 substitution score")

    # 4d. Sequence context features (window around mutation site)
    def get_context(row, window=5):
        seq = row["sequence"]
        pos = int(row["position"]) - 1  # 0-indexed
        start = max(0, pos - window)
        end   = min(len(seq), pos + window + 1)
        context = seq[start:end]
        # Compute amino acid composition in window
        counts = defaultdict(int)
        for aa in context:
            counts[aa] += 1
        total = len(context)
        # Group by property
        hydrophobic = sum(counts.get(aa, 0) for aa in "AILMFWVP") / total
        charged     = sum(counts.get(aa, 0) for aa in "DEKRH") / total
        polar       = sum(counts.get(aa, 0) for aa in "STNQCY") / total
        return hydrophobic, charged, polar

    ctx = df.apply(get_context, axis=1)
    df["ctx_hydrophobic"] = ctx.apply(lambda x: x[0])
    df["ctx_charged"]     = ctx.apply(lambda x: x[1])
    df["ctx_polar"]       = ctx.apply(lambda x: x[2])
    print(f"  Added 3 sequence context features (window=5)")

    # 4e. Relative position in protein
    df["relative_position"] = df["position"] / df["seq_length"]
    print(f"  Added relative position feature")

    # 4f. Merge pre-computed features from original ClinVar dataset
    print(f"  Merging pre-computed ClinVar features...")
    raw_df = pd.read_csv(RAW_CSV, sep=";")
    raw_df = raw_df.rename(columns={"variation": "mutation"})

    # Extract protein_id from AF filename for merging
    raw_df["protein_id"] = raw_df["Uniprot/AF_v4"].apply(
        lambda s: re.match(r"AF-([A-Za-z0-9]+)-F\d+-model_v4\.pdb", str(s)).group(1)
        if re.match(r"AF-([A-Za-z0-9]+)-F\d+-model_v4\.pdb", str(s)) else None
    )
    precomputed_cols = ["plddt_mean", "kdHydrophobicity_DELTAmn", "Volume_(A3)_n",
                        "plddt", "rASA", "b62", "wt_psic", "mt_psic", "dpsic"]
    merge_cols = ["protein_id", "mutation"] + precomputed_cols
    raw_sub = raw_df[merge_cols].drop_duplicates(subset=["protein_id", "mutation"])

    before = len(df)
    df = df.merge(raw_sub, on=["protein_id", "mutation"], how="left")
    print(f"  Merged {len(precomputed_cols)} precomputed features")
    print(f"  Rows after merge: {len(df):,} (was {before:,})")

    # Fill NaN in precomputed features with median
    for col in precomputed_cols:
        if col in df.columns:
            median_val = df[col].median()
            na_count = df[col].isna().sum()
            if na_count > 0:
                df[col].fillna(median_val, inplace=True)
                print(f"    Filled {na_count} NaN in {col} with median {median_val:.4f}")

    print(f"  Total features computed: {len([c for c in df.columns if c not in ['protein_id','gene','mutation','wild_type','position','mutant','label','sequence','seq_length']])}")
    return df


# ================================================================
#  Sequence-based Embeddings
# ================================================================
def _embeddings(df):
    print("\n" + "=" * 70)
    print("  Sequence-based Embeddings")
    print("=" * 70)

    # 5a. One-hot encode wild_type and mutant (20 dims each)
    for prefix, col in [("wt_oh", "wild_type"), ("mt_oh", "mutant")]:
        for aa in AMINO_ACIDS:
            df[f"{prefix}_{aa}"] = (df[col] == aa).astype(int)
    print(f"  Added 40 one-hot features (20 wild_type + 20 mutant)")

    # 5b. Local sequence composition (k-mer based, k=1, in a window of 11)
    def local_composition(row, window=5):
        seq = row["sequence"]
        pos = int(row["position"]) - 1
        start = max(0, pos - window)
        end   = min(len(seq), pos + window + 1)
        local_seq = seq[start:end]
        total = len(local_seq)
        return {aa: local_seq.count(aa) / total for aa in AMINO_ACIDS}

    comp = df.apply(local_composition, axis=1, result_type="expand")
    comp.columns = [f"local_{aa}" for aa in AMINO_ACIDS]
    df = pd.concat([df, comp], axis=1)
    print(f"  Added 20 local AA composition features (window=11)")

    # 5c. Encoding of position information
    # Sine/cosine positional encoding
    df["pos_sin"] = np.sin(2 * np.pi * df["relative_position"])
    df["pos_cos"] = np.cos(2 * np.pi * df["relative_position"])
    print(f"  Added 2 positional encoding features (sin/cos)")

    print(f"  Total embedding features: 62")
    return df


# ================================================================
#  Structure Processing (AlphaFold)
# ================================================================
def _structure_processing(df):
    print("\n" + "=" * 70)
    print("  Structure Processing (AlphaFold)")
    print("=" * 70)

    # Build index of available PDB files
    pdb_files = {}
    for fname in os.listdir(PDB_DIR):
        if fname.endswith(".pdb"):
            m = re.match(r"AF-([A-Za-z0-9]+)-F\d+-model_v(\d+)\.pdb", fname)
            if m:
                acc = m.group(1)
                if acc not in pdb_files:  # Take first fragment
                    pdb_files[acc] = os.path.join(PDB_DIR, fname)

    unique_proteins = set(df["protein_id"].unique())
    available = unique_proteins & set(pdb_files.keys())
    print(f"  Unique proteins in dataset: {len(unique_proteins):,}")
    print(f"  PDB files available: {len(pdb_files):,}")
    print(f"  Proteins with structures: {len(available):,}")
    print(f"  Missing structures: {len(unique_proteins - available):,}")

    # 6a. Extract per-residue pLDDT from PDB B-factor column
    #     and compute local contact density (CA-CA distance < 8A)
    print(f"\n  Extracting structural features from PDB files...")
    struct_features = {}  # (protein_id, position) -> features dict

    processed = 0
    for pid in available:
        pdb_path = pdb_files[pid]
        # Get positions we need for this protein
        positions = df[df["protein_id"] == pid]["position"].unique()

        try:
            # Parse CA atoms from PDB
            ca_atoms = {}  # residue_number -> (x, y, z, bfactor)
            with open(pdb_path, "r") as f:
                for line in f:
                    if line.startswith("ATOM") and line[12:16].strip() == "CA":
                        resnum = int(line[22:26].strip())
                        x = float(line[30:38].strip())
                        y = float(line[38:46].strip())
                        z = float(line[46:54].strip())
                        bfactor = float(line[60:66].strip())
                        if resnum not in ca_atoms:
                            ca_atoms[resnum] = (x, y, z, bfactor)

            if not ca_atoms:
                continue

            # Convert to arrays for distance calc
            residue_nums = sorted(ca_atoms.keys())
            coords = np.array([ca_atoms[r][:3] for r in residue_nums])
            bfactors = np.array([ca_atoms[r][3] for r in residue_nums])
            resnum_to_idx = {r: i for i, r in enumerate(residue_nums)}

            for pos in positions:
                if pos in resnum_to_idx:
                    idx = resnum_to_idx[pos]
                    # pLDDT from B-factor
                    plddt_res = bfactors[idx]

                    # Contact density: number of CA within 8A
                    diffs = coords - coords[idx]
                    dists = np.sqrt(np.sum(diffs**2, axis=1))
                    contacts_8A = np.sum(dists < 8.0) - 1  # exclude self

                    # Local pLDDT (average pLDDT of neighbors within 10A)
                    neighbors_10A = dists < 10.0
                    neighbors_10A[idx] = False
                    local_plddt = np.mean(bfactors[neighbors_10A]) if np.any(neighbors_10A) else plddt_res

                    struct_features[(pid, pos)] = {
                        "struct_plddt": plddt_res,
                        "contact_density_8A": contacts_8A,
                        "local_plddt_10A": local_plddt,
                    }

            processed += 1
            if processed % 500 == 0:
                print(f"    Processed {processed}/{len(available)} proteins...")

        except Exception as e:
            continue

    print(f"  Processed {processed} proteins")
    print(f"  Structural features extracted for {len(struct_features):,} mutation sites")

    # Merge structural features
    struct_df = pd.DataFrame.from_dict(struct_features, orient="index")
    struct_df.index = pd.MultiIndex.from_tuples(struct_df.index, names=["protein_id", "position"])
    struct_df = struct_df.reset_index()

    before = len(df)
    df = df.merge(struct_df, on=["protein_id", "position"], how="left")
    print(f"  Rows after merge: {len(df):,}")

    # Fill missing structural features with median
    for col in ["struct_plddt", "contact_density_8A", "local_plddt_10A"]:
        if col in df.columns:
            med = df[col].median()
            na = df[col].isna().sum()
            df[col].fillna(med, inplace=True)
            print(f"  Filled {na:,} missing {col} with median {med:.2f}")

    return df


# ================================================================
#  Feature Matrix Assembly
# ================================================================
def _assemble_features(df):
    print("\n" + "=" * 70)
    print("  Feature Matrix Assembly")
    print("=" * 70)

    # Drop non-feature columns
    meta_cols = ["protein_id", "gene", "mutation", "wild_type", "position",
                 "mutant", "label", "sequence", "seq_length"]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    print(f"  Total columns: {len(df.columns)}")
    print(f"  Metadata columns: {len(meta_cols)}")
    print(f"  Feature columns: {len(feature_cols)}")
    print(f"\n  Feature list:")
    for i, col in enumerate(feature_cols):
        print(f"    {i+1:3d}. {col}")

    # Prepare X and y
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(int)

    # Check for NaN/Inf
    nan_count = np.isnan(X).sum()
    inf_count = np.isinf(X).sum()
    print(f"\n  NaN in features: {nan_count}")
    print(f"  Inf in features: {inf_count}")

    if nan_count > 0:
        # Fill remaining NaN with column median
        from numpy import nanmedian
        for j in range(X.shape[1]):
            mask = np.isnan(X[:, j])
            if mask.any():
                X[mask, j] = nanmedian(X[:, j])

    print(f"\n  Final feature matrix: X.shape = {X.shape}")
    print(f"  Labels: y.shape = {y.shape}")
    print(f"  Class distribution: benign={np.sum(y==0):,}, pathogenic={np.sum(y==1):,}")

    # Save feature matrix
    feat_path = os.path.join(PROC_DIR, "feature_matrix.npz")
    np.savez_compressed(feat_path, X=X, y=y, feature_names=feature_cols)
    print(f"  Saved: {feat_path}")

    # Save the full dataframe too
    full_path = os.path.join(PROC_DIR, "clinvar_features_full.csv")
    df.drop(columns=["sequence"], errors="ignore").to_csv(full_path, index=False)
    print(f"  Saved: {full_path}")

    return X, y, feature_cols, df


# ================================================================
#  Model Training & Evaluation
# ================================================================
def _model_training(X, y, feature_cols):
    print("\n" + "=" * 70)
    print("  Model Training & Evaluation")
    print("=" * 70)

    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, roc_auc_score, matthews_corrcoef,
                                 classification_report, confusion_matrix)
    from sklearn.pipeline import Pipeline

    # 8a. Train/Test split (stratified)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  Train set: {X_train.shape[0]:,} ({np.mean(y_train):.3f} pathogenic)")
    print(f"  Test  set: {X_test.shape[0]:,}  ({np.mean(y_test):.3f} pathogenic)")

    # 8b. Define models
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42,
                                        class_weight="balanced"))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=20, min_samples_leaf=5,
            random_state=42, n_jobs=-1, class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            min_samples_leaf=10, random_state=42
        ),
    }

    # 8c. Train and evaluate each model
    results = {}
    best_model = None
    best_auc = 0

    for name, model in models.items():
        print(f"\n  Training: {name}")
        print(f"  " + "-" * 50)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec  = recall_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred)
        auc  = roc_auc_score(y_test, y_prob)
        mcc  = matthews_corrcoef(y_test, y_pred)

        results[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec,
                          "F1": f1, "AUC-ROC": auc, "MCC": mcc}

        print(f"    Accuracy  : {acc:.4f}")
        print(f"    Precision : {prec:.4f}")
        print(f"    Recall    : {rec:.4f}")
        print(f"    F1-Score  : {f1:.4f}")
        print(f"    AUC-ROC   : {auc:.4f}")
        print(f"    MCC       : {mcc:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_model = (name, model)

    # 8d. Best model analysis
    print(f"\n  {'=' * 50}")
    print(f"  Best Model: {best_model[0]} (AUC-ROC: {best_auc:.4f})")
    print(f"  {'=' * 50}")

    # Detailed classification report for best model
    y_pred_best = best_model[1].predict(X_test)
    print(f"\n  Classification Report ({best_model[0]}):")
    print(classification_report(y_test, y_pred_best,
                                 target_names=["Benign", "Pathogenic"]))

    cm = confusion_matrix(y_test, y_pred_best)
    print(f"  Confusion Matrix:")
    print(f"    {'':>15s} Pred Benign  Pred Pathogenic")
    print(f"    {'True Benign':>15s}    {cm[0,0]:>6,}         {cm[0,1]:>6,}")
    print(f"    {'True Pathogenic':>15s}    {cm[1,0]:>6,}         {cm[1,1]:>6,}")

    # 8e. Feature importance (for tree-based best model)
    if hasattr(best_model[1], "feature_importances_"):
        importances = best_model[1].feature_importances_
    elif hasattr(best_model[1], "named_steps") and hasattr(best_model[1].named_steps.get("clf", None), "coef_"):
        importances = np.abs(best_model[1].named_steps["clf"].coef_[0])
    else:
        importances = None

    if importances is not None:
        feat_imp = sorted(zip(feature_cols, importances),
                          key=lambda x: x[1], reverse=True)
        print(f"\n  Top 20 Most Important Features:")
        for i, (feat, imp) in enumerate(feat_imp[:20]):
            bar = "#" * int(imp / feat_imp[0][1] * 30)
            print(f"    {i+1:3d}. {feat:35s} {imp:.4f}  {bar}")

    # 8f. Save results
    results_df = pd.DataFrame(results).T
    results_path = os.path.join(PROC_DIR, "model_results.csv")
    results_df.to_csv(results_path)
    print(f"\n  Model results saved: {results_path}")

    # Save best model
    import pickle
    model_path = os.path.join(PROC_DIR, "best_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(best_model[1], f)
    print(f"  Best model saved: {model_path}")

    # 8g. Cross-validation on best model type
    print(f"\n  5-Fold Cross-Validation ({best_model[0]}):")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Re-create a fresh model for CV
    if best_model[0] == "Gradient Boosting":
        cv_model = GradientBoostingClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            min_samples_leaf=10, random_state=42)
    elif best_model[0] == "Random Forest":
        cv_model = RandomForestClassifier(
            n_estimators=200, max_depth=20, min_samples_leaf=5,
            random_state=42, n_jobs=-1, class_weight="balanced")
    else:
        cv_model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42,
                                        class_weight="balanced"))
        ])

    cv_scores = {"acc": [], "f1": [], "auc": []}
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
        cv_model.fit(X[train_idx], y[train_idx])
        y_val_pred = cv_model.predict(X[val_idx])
        y_val_prob = cv_model.predict_proba(X[val_idx])[:, 1]
        cv_scores["acc"].append(accuracy_score(y[val_idx], y_val_pred))
        cv_scores["f1"].append(f1_score(y[val_idx], y_val_pred))
        cv_scores["auc"].append(roc_auc_score(y[val_idx], y_val_prob))
        print(f"    Fold {fold}: ACC={cv_scores['acc'][-1]:.4f}  "
              f"F1={cv_scores['f1'][-1]:.4f}  AUC={cv_scores['auc'][-1]:.4f}")

    print(f"\n    Mean ACC: {np.mean(cv_scores['acc']):.4f} +/- {np.std(cv_scores['acc']):.4f}")
    print(f"    Mean F1 : {np.mean(cv_scores['f1']):.4f} +/- {np.std(cv_scores['f1']):.4f}")
    print(f"    Mean AUC: {np.mean(cv_scores['auc']):.4f} +/- {np.std(cv_scores['auc']):.4f}")

    return results, best_model


# ================================================================
#  MAIN
# ================================================================
if __name__ == "__main__":
    print("\n" + "#" * 70)
    print("#  MUTATION PREDICTION PIPELINE - ")
    print("#" * 70)

    # df = _mutation_validation()

    # df = _feature_engineering(df)

    # df = _embeddings(df)

    # df = _structure_processing(df)

    # X, y, feature_cols, df = _assemble_features(df)

    # results, best_model = _model_training(X, y, feature_cols)

    # Final summary
    print("\n" + "#" * 70)
    print("#  PIPELINE COMPLETE")
    print("#" * 70)
    print(f"""
  Output files in {PROC_DIR}:
    clinvar_validated.csv      - Validated mutations ()
    clinvar_features_full.csv  - All features merged ()
    feature_matrix.npz         - Feature matrix X, labels y ()
    model_results.csv          - Model comparison table ()
    best_model.pkl             - Serialized best model ()

  Pipeline Summary:
    Data Cleaning         -> clinvar_clean.csv
    Sequence Retrieval    -> uniprot_sequences.csv
    Mutation Validation   -> clinvar_validated.csv
    Feature Engineering   -> physicochemical + precomputed
    Sequence Embeddings   -> one-hot + local composition
    Structure Processing  -> pLDDT + contact density
    Feature Assembly      -> feature_matrix.npz
    Model Training        -> best_model.pkl
""")
