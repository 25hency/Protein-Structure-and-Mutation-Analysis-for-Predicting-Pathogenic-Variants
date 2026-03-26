"""
Multimodal Architecture (GNN + PLM + MLP)
=========================================================
Builds the PyTorch Dataset and the main Neural Network 
combining structural graphs, functional sequences, and physics.

Partial-Modality Training
--------------------------
Structure (AlphaFold PDB) is now OPTIONAL.
Any mutation that has sequence embeddings + tabular features is accepted.
A `struct_mask` scalar (1.0 = structure present, 0.0 = missing) is returned
from the Dataset and consumed by the model to gate the GNN branch.
This expands the usable dataset from ~3,200 to ~50,000+ samples.
"""
# 
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch_geometric.data import Data, Dataset
from torch_geometric.nn import GATConv, global_mean_pool

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GRAPH_NODE_DIM    = 23   # 22 AA one-hot + 1 mutation flag
DUMMY_NODES       = 1    # placeholder graph size when PDB is missing


def _make_dummy_graph(label: float) -> Data:
    """Return a single-node, no-edge placeholder graph filled with zeros."""
    x          = torch.zeros((DUMMY_NODES, GRAPH_NODE_DIM), dtype=torch.float32)
    edge_index = torch.zeros((2, 0), dtype=torch.long)
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=torch.zeros((0, 1), dtype=torch.float32),
        target_node_idx=torch.tensor([0], dtype=torch.long),
        y=torch.tensor([label], dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MutationDataset(Dataset):
    def __init__(self, tabular_npz, embed_pt, graph_pt, clinvar_csv):
        super().__init__(None, None, None)

        # 1. Tabular physics features
        data = np.load(tabular_npz)
        self.X_tab = torch.tensor(data["X"], dtype=torch.float32)
        self.y     = torch.tensor(data["y"], dtype=torch.float32)

        # 2. ESM2 Embeddings
        # format: {(protein_id, mut): {'wt': tensor, 'mt': tensor, 'diff': tensor}}
        self.embeddings = torch.load(embed_pt, map_location="cpu", weights_only=False)

        # 3. AlphaFold graphs (optional per-protein)
        # format: {protein_id: Data(x, edge_index, edge_attr, resnum_to_idx)}
        self.structures = torch.load(graph_pt, map_location="cpu", weights_only=False)

        # 4. Metadata
        self.meta = pd.read_csv(clinvar_csv)

        # 5. Build valid index map
        #    ONLY require: sequence embedding + tabular row exist.
        #    Structure is optional → tracked in struct_available.
        self.valid_indices   = []
        self.struct_available = []   # parallel bool list

        for i in range(len(self.meta)):
            pid = self.meta.iloc[i]["protein_id"]
            mut = self.meta.iloc[i]["mutation"]
            pos = int(self.meta.iloc[i]["position"])

            # Must have sequence embedding
            if (pid, mut) not in self.embeddings:
                continue

            has_struct = (
                pid in self.structures and
                pos in self.structures[pid].resnum_to_idx
            )

            self.valid_indices.append(i)
            self.struct_available.append(has_struct)

        n_full    = sum(self.struct_available)
        n_partial = len(self.valid_indices) - n_full
        print(
            f"Mapped {len(self.valid_indices):,} samples "
            f"({n_full:,} full-modal, {n_partial:,} sequence-only) "
            f"out of {len(self.meta):,} mutations."
        )

    def len(self):
        return len(self.valid_indices)

    def get(self, idx):
        real_idx = self.valid_indices[idx]
        has_struct = self.struct_available[idx]

        pid = self.meta.iloc[real_idx]["protein_id"]
        mut = self.meta.iloc[real_idx]["mutation"]
        pos = int(self.meta.iloc[real_idx]["position"])

        # Branch 1 – Tabular
        x_tab = self.X_tab[real_idx]
        label = self.y[real_idx]

        # Branch 2 – Sequence (ESM2)
        emb_dict = self.embeddings[(pid, mut)]
        x_seq = torch.cat([
            emb_dict["wt"].float(),
            emb_dict["mt"].float(),
            emb_dict["diff"].float(),
        ], dim=0)  # [1440]

        # Branch 3 – Structure (optional)
        if has_struct:
            base_graph     = self.structures[pid]
            x_graph        = base_graph.x.clone()
            mut_flag       = torch.zeros((x_graph.size(0), 1), dtype=torch.float32)
            target_node_idx = base_graph.resnum_to_idx[pos]
            mut_flag[target_node_idx, 0] = 1.0
            x_graph = torch.cat([x_graph, mut_flag], dim=1)  # [N, 23]
            graph = Data(
                x=x_graph,
                edge_index=base_graph.edge_index,
                edge_attr=base_graph.edge_attr,
                target_node_idx=torch.tensor([target_node_idx], dtype=torch.long),
                y=label.unsqueeze(0),
            )
            struct_mask = torch.tensor([1.0], dtype=torch.float32)
        else:
            graph       = _make_dummy_graph(label.item())
            struct_mask = torch.tensor([0.0], dtype=torch.float32)

        return {
            "tabular":     x_tab,
            "sequence":    x_seq,
            "graph":       graph,
            "struct_mask": struct_mask,   # [1] — gates the GNN branch
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class MultimodalPredictor(nn.Module):
    def __init__(self, tabular_dim=87, seq_dim=1440, graph_node_dim=23, hidden_dim=256):
        super().__init__()

        # ==========================================
        # Branch 1: Structural Representation (GAT)
        # ==========================================
        self.gnn1 = GATConv(graph_node_dim, hidden_dim, heads=4, concat=False)
        self.gnn2 = GATConv(hidden_dim,     hidden_dim, heads=4, concat=False)
        self.gnn3 = GATConv(hidden_dim,     hidden_dim, heads=4, concat=False)

        self.graph_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # local + global pool
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.3),
        )

        # ==========================================
        # Branch 2: Sequence Representation (ESM2)
        # ==========================================
        self.seq_proj = nn.Sequential(
            nn.Linear(seq_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # ==========================================
        # Branch 3: Physicochemical (Tabular)
        # ==========================================
        self.tab_proj = nn.Sequential(
            nn.Linear(tabular_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
        )

        # ==========================================
        # Fusion MLP
        # fused_dim = graph(256) + seq(256) + tab(128) + mask(1) = 641
        # ==========================================
        fused_dim = hidden_dim + hidden_dim + (hidden_dim // 2) + 1

        self.fusion_network = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, batch):
        tab_x       = batch["tabular"]
        seq_x       = batch["sequence"]
        graph       = batch["graph"]
        struct_mask = batch["struct_mask"]  # [B, 1]

        # --- GNN branch ---
        x, edge_index = graph.x, graph.edge_index
        x = F.silu(self.gnn1(x, edge_index))
        x = F.silu(self.gnn2(x, edge_index))
        x = F.silu(self.gnn3(x, edge_index))

        batch_ptr       = graph.ptr[:-1]
        target_indices  = batch_ptr + graph.target_node_idx
        local_mut_feats = x[target_indices]
        global_context  = global_mean_pool(x, graph.batch)

        graph_fused = torch.cat([local_mut_feats, global_context], dim=-1)
        graph_feats = self.graph_proj(graph_fused)

        # Gate: zero-out GNN output for samples without structure
        graph_feats = graph_feats * struct_mask  # [B, 256] * [B, 1]

        # --- Sequence branch ---
        seq_feats = self.seq_proj(seq_x)

        # --- Tabular branch ---
        tab_feats = self.tab_proj(tab_x)

        # --- Fusion (include mask as explicit feature) ---
        concat_feats = torch.cat([graph_feats, seq_feats, tab_feats, struct_mask], dim=1)
        logits = self.fusion_network(concat_feats)
        return logits.squeeze(-1)
