"""
Multimodal Mutation Pathogenicity Predictor UI
==============================================
Gradio Blocks interface displaying all four outputs on a single page:
1. Pathogenicity Probability
2. Classification Label
3. Interactive 3D Mutation Visualization  (auto-generated if not already on disk)
"""

import os
import html as html_lib
import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIZ_DIR  = os.path.join(BASE_DIR, "visualizations")
PROC_DIR = os.path.join(BASE_DIR, "data_set", "processed")
MODEL_PT = os.path.join(PROC_DIR, "multimodal_best_model.pt")

os.makedirs(VIZ_DIR, exist_ok=True)


def _embed_html(html_path):
    """Wrap an HTML file in an iframe srcdoc so 3Dmol scripts run inside Gradio."""
    with open(html_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    escaped = html_lib.escape(raw, quote=True)
    return (
        f'<iframe srcdoc="{escaped}" '
        'style="width:100%;height:420px;border:1px solid #444;border-radius:8px;" '
        "sandbox=\"allow-scripts allow-same-origin\"></iframe>"
    )


def predict_mutation(protein_id, mutation):
    """
    Single-pass prediction:
      1. Parse & validate inputs.
      2. Load ALL modalities once (ESM-2, graph, tabular).
      3. Run full forward pass → probability & classification.
            4. Auto-generate 3D HTML if not already on disk, then embed it.
    """
    import torch
    from multimodal_architecture import MultimodalPredictor, _make_dummy_graph
    from inference_system import (
        extract_tabular_features, extract_esm_embeddings,
        extract_structure_graph, get_sequence, parse_input,
    )
    from visualize_mutation import generate_visualization

    try:
        protein_id = protein_id.strip()
        mutation   = mutation.strip().upper()
        print(f"\n[UI] ── Prediction: {protein_id}  {mutation} ──")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── 1. Parse & validate ───────────────────────────────────────────
        wt_aa, pos, mt_aa = parse_input(mutation)
        seq = get_sequence(protein_id)
        if seq[pos - 1] != wt_aa:
            raise ValueError(
                f"Sequence mismatch at position {pos}: "
                f"sequence has '{seq[pos-1]}', mutation states '{wt_aa}'."
            )
        mt_seq = seq[: pos - 1] + mt_aa + seq[pos:]

        # ── 2. Extract all modalities ONCE ────────────────────────────────
        print("[UI] Extracting ESM-2 sequence embeddings...")
        seq_data = extract_esm_embeddings(seq, mt_seq, pos, device).unsqueeze(0)   # [1, 1440]

        print("[UI] Extracting tabular (physicochemical) features...")
        tab_data = extract_tabular_features(wt_aa, pos, mt_aa, seq).to(device).unsqueeze(0)  # [1, 87]

        print("[UI] Loading AlphaFold structure graph...")
        try:
            graph_data  = extract_structure_graph(protein_id, pos).to(device)
            struct_mask = torch.tensor([[1.0]], dtype=torch.float32, device=device)
            has_struct  = True
        except Exception as e:
            print(f"[UI] No structure found ({e}). Sequence-only mode.")
            graph_data = _make_dummy_graph(0.0)
            graph_data.batch = torch.zeros(graph_data.x.size(0), dtype=torch.long)
            graph_data.ptr   = torch.tensor([0, graph_data.x.size(0)], dtype=torch.long)
            graph_data       = graph_data.to(device)
            struct_mask = torch.tensor([[0.0]], dtype=torch.float32, device=device)
            has_struct  = False

        # ── 3. Load model ─────────────────────────────────────────────────
        print("[UI] Loading multimodal model weights...")
        model = MultimodalPredictor().to(device)
        if os.path.exists(MODEL_PT):
            model.load_state_dict(
                torch.load(MODEL_PT, map_location=device, weights_only=True)
            )
        model.eval()

        def run_model(tab, seq_in, graph, mask):
            with torch.no_grad():
                logit = model({
                    "tabular":     tab,
                    "sequence":    seq_in,
                    "graph":       graph,
                    "struct_mask": mask,
                })
                return torch.sigmoid(logit).item()

        # ── 4. Full prediction ────────────────────────────────────────────
        prob = run_model(tab_data, seq_data, graph_data, struct_mask)
        classification = "Pathogenic (Disease-causing)" if prob > 0.50 else "Benign (Harmless)"
        print(f"[UI] Score: {prob:.4f}  →  {classification}")

        # ── 5. Branch-ablation attribution (disabled in UI) ──────────────
        # print("[UI] Computing branch-ablation attributions...")
        # prob_no_seq    = run_model(tab_data, torch.zeros_like(seq_data), graph_data, struct_mask)
        # prob_no_struct = run_model(tab_data, seq_data, graph_data, torch.zeros_like(struct_mask))
        # prob_no_tab    = run_model(torch.zeros_like(tab_data), seq_data, graph_data, struct_mask)
        #
        # contrib_seq    = abs(prob - prob_no_seq)
        # contrib_struct = abs(prob - prob_no_struct) if has_struct else 0.0
        # contrib_tab    = abs(prob - prob_no_tab)
        #
        # total = contrib_seq + contrib_struct + contrib_tab
        # if total > 1e-6:
        #     pct_seq    = round((contrib_seq    / total) * 100, 1)
        #     pct_struct = round((contrib_struct / total) * 100, 1)
        #     pct_tab    = round((contrib_tab    / total) * 100, 1)
        # else:
        #     # Model output didn't change regardless of ablation (e.g. untrained)
        #     pct_seq = pct_struct = pct_tab = 33.3
        #
        # print(f"[UI] Attribution — Seq: {pct_seq}%  Struct: {pct_struct}%  Tab: {pct_tab}%")

        # ── 6. Auto-generate 3D visualization if missing ─────────────────
        html_path = os.path.join(VIZ_DIR, f"{protein_id}_{pos}_graph_view.html")
        if not os.path.exists(html_path):
            print(f"[UI] Generating 3D visualization for {protein_id} pos={pos}...")
            try:
                generate_visualization(protein_id, pos)
            except Exception as viz_err:
                print(f"[UI] Visualization generation failed: {viz_err}")

        if os.path.exists(html_path):
            html_viz = _embed_html(html_path)
        else:
            html_viz = (
                f"<p style='color:orange;'>3D visualization could not be generated for "
                f"{protein_id} at position {pos}. "
                "AlphaFold structure may not be available locally.</p>"
            )

        return prob, classification, html_viz

    except Exception as e:
        import traceback
        traceback.print_exc()
        err = str(e)
        return 0.0, f"Error: {err}", f"<p style='color:red;font-weight:bold;'>Error: {err}</p>"

if __name__ == "__main__":
    with gr.Blocks(title="Multimodal Mutation Pathogenicity Predictor") as demo:

        # ── Title ────────────────────────────────────────────────────────
        gr.Markdown("# 🧬 Multimodal Mutation Pathogenicity Predictor")
        gr.Markdown(
            "*Predicting disease impact using Sequence (ESM-2), "
            "Structure (AlphaFold GNN), and Physicochemical properties.*"
        )

        # ── Inputs ───────────────────────────────────────────────────────
        gr.Markdown("## Input")
        with gr.Row():
            protein_id_input = gr.Textbox(
                label="Protein ID",
                placeholder="e.g., P04637",
                info="UniProt accession ID",
            )
            mutation_input = gr.Textbox(
                label="Mutation",
                placeholder="e.g., R273H",
                info="Format: WT[Position]MT  (e.g., R273H = Arg→His at position 273)",
            )
        predict_btn = gr.Button("🔬 Predict", size="lg", variant="primary")

        # ── Results ──────────────────────────────────────────────────────
        gr.Markdown("## Results")
        with gr.Row():

            # Left column: metrics
            with gr.Column(scale=1):
                gr.Markdown("### 📊 Prediction Metrics")
                prob_output = gr.Number(
                    label="Pathogenicity Probability (0 = Benign, 1 = Pathogenic)",
                    value=0.0,
                    interactive=False,
                )
                classification_output = gr.Textbox(
                    label="Classification",
                    value="",
                    interactive=False,
                )

            # Right column: 3D viewer
            with gr.Column(scale=1):
                gr.Markdown("### 🌐 3D Mutation Visualization")
                html_output = gr.HTML(
                    value="<p style='color:#6fcf97;'>Submit a prediction to view the 3D structure.</p>"
                )

        # ── Wire-up ──────────────────────────────────────────────────────
        predict_btn.click(
            fn=predict_mutation,
            inputs=[protein_id_input, mutation_input],
            outputs=[prob_output, classification_output, html_output],
            show_progress=True,
        )

    demo.launch(inbrowser=True, share=False)
