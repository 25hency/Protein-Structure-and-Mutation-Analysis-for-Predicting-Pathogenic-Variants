"""
Deep Learning Training and Evaluation Pipeline
=============================================================
Orchestrates PyTorch optimization, dynamic struct-sequence-tabular batching,
Cosine Annealing LR, and rigorous protein-level stratification.
"""

import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score
import numpy as np
import pandas as pd

from multimodal_architecture import MutationDataset, MultimodalPredictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "data_set", "processed")

# Inputs
TAB_NPZ  = os.path.join(PROC_DIR, "feature_matrix.npz")
ESM_PT   = os.path.join(PROC_DIR, "esm2_embeddings.pt")
GRAPH_PT = os.path.join(PROC_DIR, "af_structural_graphs.pt")
META_CSV = os.path.join(PROC_DIR, "clinvar_validated.csv")

# Outputs
MODEL_OUT = os.path.join(PROC_DIR, "multimodal_best_model.pt")
RESULTS_CSV = os.path.join(PROC_DIR, "model_results.csv")

# Hyperparameters
BATCH_SIZE = 32
EPOCHS     = 20
LR         = 5e-4
PATIENCE   = 4

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    
    for batch in dataloader:
        # Move dict items to device
        b_tab        = batch["tabular"].to(device)
        b_seq        = batch["sequence"].to(device)
        b_graph      = batch["graph"].to(device)
        b_smask      = batch["struct_mask"].to(device)  # [B, 1]

        labels  = b_graph.y.to(device)

        optimizer.zero_grad()

        logits = model({
            "tabular":     b_tab,
            "sequence":    b_seq,
            "graph":       b_graph,
            "struct_mask": b_smask,
        }) # [B]
        
        loss = criterion(logits, labels.float())
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_preds.extend(probs)
        all_labels.extend(labels.cpu().numpy())
        
    avg_loss = total_loss / len(dataloader)
    auc = roc_auc_score(all_labels, all_preds)
    return avg_loss, auc

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in dataloader:
            b_tab        = batch["tabular"].to(device)
            b_seq        = batch["sequence"].to(device)
            b_graph      = batch["graph"].to(device)
            b_smask      = batch["struct_mask"].to(device)  # [B, 1]
            labels       = b_graph.y.to(device)

            logits = model({
                "tabular":     b_tab,
                "sequence":    b_seq,
                "graph":       b_graph,
                "struct_mask": b_smask,
            })
            
            loss = criterion(logits, labels.float())
            total_loss += loss.item()
            
            probs = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(probs)
            all_labels.extend(labels.cpu().numpy())
            
    avg_loss = total_loss / len(dataloader)
    binary_preds = (np.array(all_preds) > 0.5).astype(int)
    
    metrics = {
        "loss": avg_loss,
        "auc": roc_auc_score(all_labels, all_preds),
        "pr_auc": average_precision_score(all_labels, all_preds),
        "acc": accuracy_score(all_labels, binary_preds),
        "f1": f1_score(all_labels, binary_preds),
        "mcc": matthews_corrcoef(all_labels, binary_preds)
    }
    return metrics, all_preds, all_labels


def split_by_protein(dataset, train_frac=0.8, val_frac=0.1):
    """
    Ensures mutations belonging to the same protein stay in the same split 
    to avoid data leakage evaluating structural properties.
    """
    valid_indices = dataset.valid_indices
    meta = dataset.meta.iloc[valid_indices]
    
    unique_proteins = meta["protein_id"].unique()
    np.random.shuffle(unique_proteins)
    
    n_train = int(len(unique_proteins) * train_frac)
    n_val   = int(len(unique_proteins) * val_frac)
    
    train_prots = set(unique_proteins[:n_train])
    val_prots   = set(unique_proteins[n_train : n_train+n_val])
    test_prots  = set(unique_proteins[n_train+n_val:])
    
    train_idx = [i for i, pid in enumerate(meta["protein_id"]) if pid in train_prots]
    val_idx   = [i for i, pid in enumerate(meta["protein_id"]) if pid in val_prots]
    test_idx  = [i for i, pid in enumerate(meta["protein_id"]) if pid in test_prots]
    
    return train_idx, val_idx, test_idx


def main():
    print("\n" + "=" * 70)
    print("  Multimodal Deep Learning Training")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Training on Compute Device: {device}")
    
    print("\n  Loading massive multimodal datasets into memory...")
    dataset = MutationDataset(TAB_NPZ, ESM_PT, GRAPH_PT, META_CSV)
    
    print("\n  Generating rigorous protein-level splits...")
    train_idx, val_idx, test_idx = split_by_protein(dataset)
    
    from torch.utils.data import Subset
    train_ds = Subset(dataset, train_idx)
    val_ds   = Subset(dataset, val_idx)
    test_ds  = Subset(dataset, test_idx)
    
    print(f"   Train samples: {len(train_ds):,}")
    print(f"   Val samples:   {len(val_ds):,}")
    print(f"   Test samples:  {len(test_ds):,}")
    
    # Use PyTorch Geometric DataLoader to batch the irregular spatial graphs 
    # and standard tensors simultaneously
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # Handle massive Class Imbalance
    labels = dataset.y[train_idx].numpy()
    pos_weight = (len(labels) - np.sum(labels)) / np.sum(labels)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    print(f"   Applied Pathogenic Class Weight: {pos_weight:.2f}")
    
    # Initialize Core Model
    model = MultimodalPredictor().to(device)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)
    
    # Enable TensorBoard tracking (Step 24 Implementation)
    writer = SummaryWriter(log_dir=os.path.join(BASE_DIR, "runs", "multimodal_model"))
    print(f"\n  Initialized TensorBoard. Run `tensorboard --logdir runs` to view.")
    
    print("\n  Starting Training Loop...")
    print(f"  {'Epoch':<6} | {'Train Loss':<12} | {'Val Loss':<10} | {'Val AUC':<10} | {'Val F1':<10}")
    print("-" * 60)
    
    best_val_auc = 0
    patience_counter = 0
    
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_auc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        
        # Scheduler Step
        scheduler.step()
        
        print(f"  {epoch:<6} | {tr_loss:<12.4f} | {val_metrics['loss']:<10.4f} | {val_metrics['auc']:<10.4f} | {val_metrics['f1']:<10.4f}")
        
        # Log Metrics to TensorBoard
        writer.add_scalar("Loss/Train", tr_loss, epoch)
        writer.add_scalar("Loss/Validation", val_metrics["loss"], epoch)
        writer.add_scalar("AUC/Validation", val_metrics["auc"], epoch)
        writer.add_scalar("F1/Validation", val_metrics["f1"], epoch)
        
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_OUT)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n  Early stopping triggered at epoch {epoch}")
                break

    # ==========================================
    # Final Benchmark Evaluation
    # ==========================================
    print("\n" + "=" * 70)
    print("  Independent Hold-Out Verification")
    print("=" * 70)
    
    model.load_state_dict(torch.load(MODEL_OUT))
    test_metrics, preds, labels = evaluate(model, test_loader, criterion, device)
    
    print(f"  Final Test Metrics on strictly un-seen structurally distinct proteins:")
    print(f"    ROC-AUC  : {test_metrics['auc']:.4f}")
    print(f"    PR-AUC   : {test_metrics['pr_auc']:.4f}")
    print(f"    Accuracy : {test_metrics['acc']:.4f}")
    print(f"    F1 Score : {test_metrics['f1']:.4f}")
    print(f"    MCC      : {test_metrics['mcc']:.4f}")

    # Append multimodal metrics into the shared model comparison CSV.
    binary_preds = (np.array(preds) > 0.5).astype(int)
    multimodal_row = {
        "Accuracy": test_metrics["acc"],
        "Precision": precision_score(labels, binary_preds, zero_division=0),
        "Recall": recall_score(labels, binary_preds, zero_division=0),
        "F1": test_metrics["f1"],
        "AUC-ROC": test_metrics["auc"],
        "MCC": test_metrics["mcc"],
    }

    if os.path.exists(RESULTS_CSV):
        results_df = pd.read_csv(RESULTS_CSV, index_col=0)
    else:
        results_df = pd.DataFrame(columns=["Accuracy", "Precision", "Recall", "F1", "AUC-ROC", "MCC"])

    results_df.loc["Multimodal (GAT+ESM2+MLP)"] = multimodal_row
    results_df.to_csv(RESULTS_CSV)
    print(f"  Updated model comparison table: {RESULTS_CSV}")
    
    # Store Final evaluation to TensorBoard hparams logic or summary
    writer.add_text("Final_Test_AUC", str(test_metrics['auc']))
    writer.add_text("Final_Test_F1", str(test_metrics['f1']))
    writer.close()
    
    print(f"\n  Saved robust Model Checkpoint: {MODEL_OUT}")
    print("  PIPELINE COMPLETE.")

if __name__ == "__main__":
    main()
