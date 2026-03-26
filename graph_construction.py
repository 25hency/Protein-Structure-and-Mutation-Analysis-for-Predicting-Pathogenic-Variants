"""
Structural Graph Construction (Data Pipeline for GNN)
==============================================================
Reads AlphaFold PDB structures and creates PyTorch Geometric `Data`
graphs where nodes = residues, edges = 8 Angstrom contacts.
"""

import os
import re
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "data_set", "processed")
IN_CSV   = os.path.join(PROC_DIR, "clinvar_validated.csv")
PDB_DIR  = os.path.join(BASE_DIR, "data_set", "dataset", "alphafold", "human_structures")
OUT_PT   = os.path.join(PROC_DIR, "af_structural_graphs.pt")

AMINO_ACIDS = list("ARNDCQEGHILKMFPSTWYV")
AA_TO_IDX   = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
DISTANCE_THRESHOLD = 8.0  # Angstroms

def parse_pdb_to_graph(pdb_path, protein_id):
    """
    Parses a single PDB file to create local AlphaCarbon-based Torch graphs.
    """
    ca_atoms = []
    
    with open(pdb_path, "r") as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                resname  = line[17:20].strip()
                resnum   = int(line[22:26].strip())
                x        = float(line[30:38].strip())
                y        = float(line[38:46].strip())
                z        = float(line[46:54].strip())
                bfactor  = float(line[60:66].strip())  # AlphaFold pLDDT
                
                # Standardize 3-letter to 1-letter
                aa_map = {'ALA':'A', 'ARG':'R', 'ASN':'N', 'ASP':'D', 'CYS':'C',
                          'GLN':'Q', 'GLU':'E', 'GLY':'G', 'HIS':'H', 'ILE':'I',
                          'LEU':'L', 'LYS':'K', 'MET':'M', 'PHE':'F', 'PRO':'P',
                          'SER':'S', 'THR':'T', 'TRP':'W', 'TYR':'Y', 'VAL':'V'}
                aa1 = aa_map.get(resname, 'X')
                
                ca_atoms.append({
                    "resnum": resnum,
                    "aa": aa1,
                    "coord": np.array([x, y, z]),
                    "plddt": bfactor
                })
                
    if not ca_atoms:
        return None
        
    num_nodes = len(ca_atoms)
    
    # Pre-allocate node features [N, 20 (AA) + 1 (pLDDT) + 1 (RelPos)]
    X = torch.zeros((num_nodes, 22), dtype=torch.float32)
    coords = np.zeros((num_nodes, 3), dtype=np.float32)
    
    resnum_to_idx = {}
    
    for i, atom in enumerate(ca_atoms):
        resnum_to_idx[atom["resnum"]] = i
        coords[i] = atom["coord"]
        
        # Feature: One-Hot AA
        aa_idx = AA_TO_IDX.get(atom["aa"], -1)
        if aa_idx >= 0:
            X[i, aa_idx] = 1.0
            
        # Feature: Normalized pLDDT (0 to 1)
        X[i, 20] = atom["plddt"] / 100.0
        
        # Feature: Relative sequence position
        X[i, 21] = atom["resnum"] / float(ca_atoms[-1]["resnum"])
        
    # Vectorized distance computation
    diffs = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dists = np.sqrt(np.sum(diffs ** 2, axis=-1))
    
    # Create Edge Index for entries < 8 Angstrom
    src_nodes, dst_nodes = np.where((dists < DISTANCE_THRESHOLD) & (dists > 0)) # Exclude self-loops
    
    edge_index = torch.tensor(np.vstack([src_nodes, dst_nodes]), dtype=torch.long)
    edge_attr = torch.tensor(dists[src_nodes, dst_nodes], dtype=torch.float32).unsqueeze(1)
    
    # Pack into PyTorch Geometric Data object
    graph = Data(x=X, edge_index=edge_index, edge_attr=edge_attr)
    graph.resnum_to_idx = resnum_to_idx  # Store mapping so PyTorch Dataset can tag mutation nodes later
    
    return graph

def main():
    print("\n" + "=" * 70)
    print("  Structural Graph Construction (PyTorch Geometric)")
    print("=" * 70)
    
    df = pd.read_csv(IN_CSV)
    unique_proteins = set(df["protein_id"].unique())
    print(f"  Target proteins in dataset: {len(unique_proteins):,}")
    
    # Match AF files to Protein IDs
    pdb_files = {}
    for fname in os.listdir(PDB_DIR):
        if fname.endswith(".pdb"):
            m = re.match(r"AF-([A-Za-z0-9]+)-F\d+-model_v\d+\.pdb", fname)
            if m:
                acc = m.group(1)
                if acc not in pdb_files and acc in unique_proteins:
                    pdb_files[acc] = os.path.join(PDB_DIR, fname)
                    
    print(f"  PDB structures matched locally: {len(pdb_files):,}")
    
    graphs = {}
    missing_count = 0
    
    print("\n  Parsing structures into spatial PyTorch Geometric graphs...")
    for pid, pdb_path in tqdm(pdb_files.items(), total=len(pdb_files)):
        try:
            g = parse_pdb_to_graph(pdb_path, pid)
            if g is not None:
                graphs[pid] = g
            else:
                missing_count += 1
        except Exception as e:
            missing_count += 1
            
    print(f"\n  Successfully constructed {len(graphs):,} graphs.")
    if missing_count > 0:
        print(f"  Failed/Empty proteins: {missing_count}")
        
    print(f"  Saving graphs dictionary to {OUT_PT}...")
    torch.save(graphs, OUT_PT)
    
    sz = os.path.getsize(OUT_PT) / (1024*1024)
    print(f"  Graph database size: {sz:.1f} MB")


if __name__ == "__main__":
    main()
