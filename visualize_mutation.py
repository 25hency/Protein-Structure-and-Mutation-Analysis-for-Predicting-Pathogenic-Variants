"""
3D Mutation Visualizer
======================
Generates an interactive HTML representation of the AlphaFold structure,
centering on the mutated residue and highlighting the <8A neighborhood graph.
"""

import os
import torch
import py3Dmol
from inference_system import extract_structure_graph

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(BASE_DIR, "visualizations")
PDB_DIR  = os.path.join(BASE_DIR, "data_set", "dataset", "alphafold", "human_structures")

os.makedirs(OUT_DIR, exist_ok=True)

def generate_visualization(protein_id, position):
    print("\n" + "=" * 60)
    print(f"  3D STRUCTURAL VISUALIZATION")
    print(f"  Mapping local environment for {protein_id} at position {position}")
    print("=" * 60)
    
    # Locate PDB
    pdb_path = None
    for f in os.listdir(PDB_DIR):
        if f.endswith(".pdb") and protein_id in f:
            pdb_path = os.path.join(PDB_DIR, f)
            break
            
    if not pdb_path:
        print(f"  [Error] No AlphaFold structure found for {protein_id}")
        return
        
    with open(pdb_path, "r") as f:
        pdb_data = f.read()
        
    # Get spatial neighbors using our exact GNN logic (<8 Angstrom)
    graph = extract_structure_graph(protein_id, position)
    
    # Extract the true neighbors from PyTorch Geometric edge_index
    target_idx = graph.target_node_idx.item()
    edges = graph.edge_index
    
    # Find all nodes connected to the target index
    # Format: [2, num_edges] -> src, dst
    connected_mask = (edges[0] == target_idx) | (edges[1] == target_idx)
    neighbor_indices = torch.cat([edges[0][connected_mask], edges[1][connected_mask]]).unique().tolist()
    
    # Map graph indices back to PDB residue numbers
    idx_to_resnum = {v: k for k, v in graph.resnum_to_idx.items()}
    neighbor_resnums = [idx_to_resnum[i] for i in neighbor_indices]
    
    # Build robust py3Dmol View
    view = py3Dmol.view(width=800, height=600)
    view.addModel(pdb_data, "pdb")
    
    # 1. Base style: Cartoon representation in muted green
    view.setStyle({'model': -1}, {'cartoon': {'color': '#6fcf97'}})
    
    # 2. Highlight the specific mutation (Red, stick configuration)
    view.addStyle({'resi': str(position)}, {'stick': {'colorscheme': 'redCarbon', 'radius': 0.25}})
    view.addSurface(py3Dmol.VDW, {'opacity': 0.6, 'color': 'red'}, {'resi': str(position)})
    
    # 3. Highlight the Local Graph Neighborhood (Yellow, stick configuration)
    for n_res in neighbor_resnums:
        if n_res != position:
            view.addStyle({'resi': str(n_res)}, {'stick': {'colorscheme': 'yellowCarbon', 'radius': 0.15}})
            
    # 4. Zoom to exactly the region the Multimodal GNN 'sees'
    view.zoomTo({'resi': str(position)})
    
    # Save the output HTML interaction map
    out_file = os.path.join(OUT_DIR, f"{protein_id}_{position}_graph_view.html")
    html_content = view._make_html()
    
    with open(out_file, "w") as f:
        f.write(html_content)
        
    print(f"  Graph Neighborhood properly resolved ({len(neighbor_resnums)-1} contact neighbors).")
    print(f"  Successfully wrote interactive 3D map: {out_file}")
    print("  Open this file in any web browser to explore the mutation environment.")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python visualize_mutation.py <Protein_ID> <Position>")
        print("Example: python visualize_mutation.py P04637 273")
    else:
        pid = sys.argv[1]
        pos = int(sys.argv[2])
        generate_visualization(pid, pos)
