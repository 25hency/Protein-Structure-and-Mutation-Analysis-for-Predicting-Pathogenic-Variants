"""
Interpretability Analysis Module
================================
Uses Captum to perform Feature Attribution tracking (Integrated Gradients) 
to establish which pathways of the Multimodal Network (PDB graph vs ESM2 seq vs Physicochemical)
are contributing the most to a specific prediction.
"""

import os
import torch
import numpy as np

# Captum for advanced model interpretability
from captum.attr import IntegratedGradients

from multimodal_architecture import MultimodalPredictor
from inference_system import extract_tabular_features, extract_esm_embeddings, extract_structure_graph, get_sequence, parse_input

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "data_set", "processed")
MODEL_PT = os.path.join(PROC_DIR, "multimodal_best_model.pt")

def analyze_mutation(protein_id, mutation):
    print("\n" + "=" * 60)
    print(f"  INTERPRETABILITY ANALYSIS (Integrated Gradients)")
    print(f"  Target: {protein_id} | {mutation}")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Model Loader
    model = MultimodalPredictor().to(device)
    if os.path.exists(MODEL_PT):
        model.load_state_dict(torch.load(MODEL_PT, map_location=device))
    model.eval()
    
    # 2. Extract Data Modalities
    wt_aa, pos, mt_aa = parse_input(mutation)
    seq = get_sequence(protein_id)
    mt_seq = seq[:pos-1] + mt_aa + seq[pos:]
    
    # Needs gradients to backpropagate attribution rules
    tab_data = extract_tabular_features(wt_aa, pos, mt_aa, seq).to(device).unsqueeze(0).requires_grad_()
    seq_data = extract_esm_embeddings(seq, mt_seq, pos, device).to(device).unsqueeze(0).requires_grad_()
    
    graph_data = extract_structure_graph(protein_id, pos).to(device)
    graph_data.x.requires_grad_()
    
    # Create wrapper to isolate distinct branches for Captum's forward signature rules
    class WrapperModel(torch.nn.Module):
        def __init__(self, core_model, base_graph):
            super().__init__()
            self.core = core_model
            self.graph = base_graph
            
        def forward(self, tab, seq, x_graph):
            g_clone = self.graph.clone()
            g_clone.x = x_graph
            return self.core({"tabular": tab, "sequence": seq, "graph": g_clone})
            
    wrapped_model = WrapperModel(model, graph_data)
    
    # 3. Apply Integrated Gradients
    ig = IntegratedGradients(wrapped_model)
    
    print(f"  Calculating continuous integral attributions across networks...")
    
    # Generate baseline (zeroed tensors)
    base_tab = torch.zeros_like(tab_data)
    base_seq = torch.zeros_like(seq_data)
    base_graph_x = torch.zeros_like(graph_data.x)
    
    attributions, delta = ig.attribute(
        inputs=(tab_data, seq_data, graph_data.x),
        baselines=(base_tab, base_seq, base_graph_x),
        n_steps=50,
        return_convergence_delta=True
    )
    
    attr_tab, attr_seq, attr_graph_x = attributions
    
    # 4. Collapse attributions into domain-level scores
    score_tabular = torch.sum(torch.abs(attr_tab)).item()
    score_seq     = torch.sum(torch.abs(attr_seq)).item()
    score_graph   = torch.sum(torch.abs(attr_graph_x)).item()
    
    total = score_tabular + score_seq + score_graph
    
    print(f"\n  [ATTRIBUTION BREAKDOWN]")
    print(f"  Feature Importance assigned by Multimodal Layers:")
    print(f"    {'Sequence Pathway (ESM2)':<35} | {score_seq/total:6.1%} | Raw Attn Sum: {score_seq:.2f}")
    print(f"    {'Structure Pathway (AF Graph)':<35} | {score_graph/total:6.1%} | Raw Attn Sum: {score_graph:.2f}")
    print(f"    {'Chemistry Pathway (Tabular)':<35} | {score_tabular/total:6.1%} | Raw Attn Sum: {score_tabular:.2f}")
    
    # Break down the tabular physics branch
    print(f"\n  Top 3 Activating Physicochemical Features:")
    tab_mags = torch.abs(attr_tab).cpu().detach().numpy().flatten()
    top_indices = np.argsort(tab_mags)[::-1][:3]
    for _i, idx in enumerate(top_indices):
        print(f"    - Index {idx}: Magnitude {tab_mags[idx]:.4f}")
        
    print("\n  =================================================")

if __name__ == "__main__":
    analyze_mutation("P04637", "R273H")
