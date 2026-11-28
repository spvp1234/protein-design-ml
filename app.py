import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import joblib
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components

# ============================================================
# CONFIGURATION
# ============================================================
MASTER_CSV_PATH = "outputs/master_dataset.csv"
OUTPUT_BASE_DIR = "outputs"
ENSEMBLE_MODEL_PATH = os.path.join(OUTPUT_BASE_DIR, "ensemble_model.pkl")
METRICS_JSON_PATH = os.path.join(OUTPUT_BASE_DIR, "model_metrics.json")

st.set_page_config(
    page_title="OncoFusion AI Dashboard",
    layout="wide",
    page_icon="🧬"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .protein-header {font-size: 1.4em; font-weight: 700; color: #1a1a2e; margin-bottom: 4px;}
    .protein-subheader {font-size: 0.95em; color: #555; margin-bottom: 12px;}
    .badge-oncogenic {background:#ff4b4b; color:white; padding:4px 12px; border-radius:20px; font-weight:700; font-size:0.9em;}
    .badge-benign {background:#21c55d; color:white; padding:4px 12px; border-radius:20px; font-weight:700; font-size:0.9em;}
    .metric-card {background:#f5f7fa; border-radius:10px; padding:12px 16px; margin-bottom:8px; border-left: 4px solid #1f77b4;}
    .metric-label {font-size:0.8em; color:#888; text-transform:uppercase; letter-spacing:0.05em;}
    .metric-value {font-size:1.3em; font-weight:700; color:#1a1a2e;}
    .leakage-note {background:#fff3cd; border:1px solid #ffc107; border-radius:8px; padding:10px 14px; font-size:0.88em; color:#856404;}
</style>
""", unsafe_allow_html=True)

st.title("🧬 OncoFusion AI — Biophysical Discovery Dashboard")
st.markdown("Structural instability · Allosteric rewiring · Cryptic pockets · Oncogenic classification")

# ============================================================
# 1. LOAD DATA
# ============================================================
if not os.path.exists(MASTER_CSV_PATH):
    st.error(f"Master dataset not found at `{MASTER_CSV_PATH}`. Please run `python main.py` first.")
    st.stop()

df = pd.read_csv(MASTER_CSV_PATH)

# Build display names: "ACTN4-ACTN1 — Alpha-actinin-4 / Alpha-actinin-1" if name available
def make_display_name(row):
    cid = str(row.get("variant_id", ""))
    name = str(row.get("protein_name", "")).strip()
    if name and name != "nan" and name.lower() != cid.lower():
        return f"{cid} — {name}"
    return cid

df["_display_name"] = df.apply(make_display_name, axis=1)

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.header("⚙️ Analysis Controls")
display_options = df["_display_name"].tolist()
selected_display = st.sidebar.selectbox("Select Protein Variant", display_options)
selected_variant_id = df.loc[df["_display_name"] == selected_display, "variant_id"].iloc[0]
prot_data = df[df["variant_id"] == selected_variant_id].iloc[0]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Dataset size:** {len(df)} entries")
n_drivers = int((df["label"] == 1).sum())
n_controls = int((df["label"] == 0).sum())
st.sidebar.markdown(f"**Oncogenic drivers:** {n_drivers}  |  **Controls:** {n_controls}")

# ============================================================
# TABS
# ============================================================
tab_protein, tab_model, tab_classify = st.tabs([
    "🔬 Protein Explorer",
    "📊 Model Analysis",
    "🤖 Classify New Variant"
])

# ============================================================
# TAB 1: PROTEIN EXPLORER
# ============================================================
with tab_protein:
    # --- Header Row ---
    is_oncogenic = int(prot_data.get("label", 0)) == 1
    badge_html = (
        '<span class="badge-oncogenic">🚨 ONCOGENIC DRIVER</span>'
        if is_oncogenic else
        '<span class="badge-benign">✅ BENIGN CONTROL</span>'
    )
    pname = str(prot_data.get("protein_name", "")).strip()
    if pname and pname != "nan":
        st.markdown(f'<div class="protein-header">{selected_variant_id}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="protein-subheader">{pname}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="protein-header">{selected_variant_id}</div>', unsafe_allow_html=True)
    st.markdown(badge_html, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("📋 Biophysical Markers")

        def metric_card(label, value, unit=""):
            try:
                v = float(value)
                display = f"{v:.4f}{unit}"
            except (ValueError, TypeError):
                display = str(value)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{display}</div>
            </div>""", unsafe_allow_html=True)

        metric_card("Allosteric Coupling (DCCM)", prot_data.get("inter_domain_coupling", 0))
        metric_card("SASA Ratio (Surface Unmasking)", prot_data.get("sasa_ratio", 0))
        metric_card("Junction Flexibility (RMSF)", prot_data.get("junction_mean_rmsf", 0), " Å")
        metric_card("Max Cryptic Pocket Volume", prot_data.get("max_pocket_vol", 0), " Å³")
        metric_card("Pocket Persistence", f"{prot_data.get('pocket_persistence', 0)*100:.1f}%")
        metric_card("ENM Instability Score", prot_data.get("enm_instability", 0))

        # pLDDT if available
        if "mean_plddt" in prot_data.index:
            st.markdown("---")
            st.markdown("**ESMFold Confidence (pLDDT)**")
            metric_card("Whole-Chain pLDDT", prot_data.get("mean_plddt", 0))
            if is_oncogenic and "plddt_drop" in prot_data.index:
                metric_card("Junction pLDDT Drop", prot_data.get("plddt_drop", 0))

        # Leakage note
        st.markdown("""
        <div class="leakage-note">
        ⚠️ <strong>Note on model features:</strong> <code>inter_domain_coupling</code> is structurally 0.0 for
        single-gene controls (no junction exists). This is biologically valid but acts as a strong discriminator.
        Treat cross-validation AUC conservatively — always validate on held-out external data.
        </div>""", unsafe_allow_html=True)

    with col2:
        st.subheader("🔬 3D Structural Visualization")

        folder_path = os.path.join(OUTPUT_BASE_DIR, selected_variant_id)
        pdb_path = None
        if os.path.exists(folder_path):
            files = os.listdir(folder_path)
            esm_f  = next((f for f in files if f.endswith("_esmfold.pdb")), None)
            fix_f  = next((f for f in files if f.endswith("_fixed.pdb") or f == "fixed_structure.pdb"), None)
            any_p  = next((f for f in files if f.endswith(".pdb")), None)
            chosen = esm_f or fix_f or any_p
            if chosen:
                pdb_path = os.path.join(folder_path, chosen)

        if pdb_path and os.path.exists(pdb_path):
            with open(pdb_path, 'r') as f:
                pdb_data = f.read()
            # Escape backticks to avoid breaking JS template literal
            pdb_data_escaped = pdb_data.replace("`", "\\`")
            html_content = f"""
            <div style="height:500px;width:100%;position:relative;">
                <script src="https://3dmol.org/build/3Dmol-min.js"></script>
                <div id="mol-viewer" style="height:500px;width:100%;"></div>
                <script>
                    (function() {{
                        var viewer = $3Dmol.createViewer('mol-viewer', {{ backgroundColor: '#f8f9fa' }});
                        viewer.addModel(`{pdb_data_escaped}`, 'pdb');
                        viewer.setStyle({{}}, {{ cartoon: {{ color: 'spectrum' }} }});
                        viewer.zoomTo();
                        viewer.render();
                    }})();
                </script>
            </div>"""
            components.html(html_content, height=510)
        else:
            st.info("No PDB structure file found for this entry. Run `python main.py` to generate structures.")

    st.markdown("---")
    # --- BOTTOM: DCCM + Pocket Analysis ---
    btab1, btab2, btab3 = st.tabs(["🕸️ Allosteric Network (DCCM)", "🕳️ Cryptic Pocket", "📈 Feature Radar"])

    with btab1:
        matrix_path = os.path.join(OUTPUT_BASE_DIR, selected_variant_id, f"{selected_variant_id}_dccm.npy")
        if os.path.exists(matrix_path):
            matrix = np.load(matrix_path)
            fig = px.imshow(
                matrix,
                labels=dict(x="Residue", y="Residue", color="Correlation"),
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                title=f"DCCM — {selected_variant_id}"
            )
            fig.update_layout(width=750, height=650)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("DCCM matrix not available for this variant (single-gene controls do not have cross-domain coupling).")

    with btab2:
        max_pv = float(prot_data.get("max_pocket_vol", 0))
        pp     = float(prot_data.get("pocket_persistence", 0))
        sasa_r = float(prot_data.get("sasa_ratio", 1))
        st.metric("Max Void Volume", f"{max_pv:.2f} Å³")
        st.metric("Pocket Persistence", f"{pp*100:.1f}%")
        if max_pv > 200 and pp > 0.3:
            st.success("💊 **Druggable Pocket Detected**: High volume + persistent exposure. Suitable for in-silico docking.")
        elif max_pv > 100:
            st.warning("⚗️ Moderate pocket — possible transient druggability.")
        else:
            st.info("No significant cryptic pocket detected.")
        if sasa_r > 5:
            st.success("💡 High SASA ratio: hydrophobic unmasking at the junction domain boundary.")

    with btab3:
        # Radar chart of key features vs cohort median
        radar_feats = ["mean_rmsf", "inter_domain_coupling", "sasa_ratio",
                       "enm_instability", "max_pocket_vol", "pocket_persistence"]
        radar_feats = [f for f in radar_feats if f in df.columns]
        cohort_med = df[radar_feats].median()
        prot_vals = prot_data[radar_feats].fillna(0)

        # Normalize 0-1 per feature across full dataset
        feat_max = df[radar_feats].max().replace(0, 1)
        prot_norm = (prot_vals / feat_max).clip(0, 1).tolist()
        med_norm  = (cohort_med / feat_max).clip(0, 1).tolist()

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=prot_norm + [prot_norm[0]],
            theta=radar_feats + [radar_feats[0]],
            fill='toself', name=selected_variant_id,
            line_color='#ff4b4b' if is_oncogenic else '#21c55d'
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=med_norm + [med_norm[0]],
            theta=radar_feats + [radar_feats[0]],
            fill='toself', name='Cohort Median',
            line_color='#aaa', fillcolor='rgba(170,170,170,0.15)'
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True,
            title=f"Feature Profile: {selected_variant_id} vs Cohort Median"
        )
        st.plotly_chart(fig_radar, use_container_width=True)


# ============================================================
# TAB 2: MODEL ANALYSIS
# ============================================================
with tab_model:
    st.header("📊 Ensemble Model Analysis")
    st.markdown("Biophysical ensemble (Random Forest + Gradient Boosting) trained on the full variant cohort.")

    # --- Metrics Summary ---
    if os.path.exists(METRICS_JSON_PATH):
        with open(METRICS_JSON_PATH) as f:
            mets = json.load(f)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ROC-AUC (CV Mean)", f"{mets.get('roc_auc_mean', 0):.4f}",
                  delta=f"±{mets.get('roc_auc_std', 0):.4f}")
        m2.metric("Accuracy (CV Mean)", f"{mets.get('accuracy_mean', 0)*100:.1f}%",
                  delta=f"±{mets.get('accuracy_std', 0)*100:.1f}%")
        m3.metric("F1 Score", f"{mets.get('f1_mean', 0)*100:.1f}%")
        m4.metric("Average Precision", f"{mets.get('average_precision', 0):.4f}")

        col_d, col_e = st.columns(2)
        with col_d:
            st.caption(f"Dataset: {mets.get('total_samples', 0)} proteins "
                       f"({mets.get('drivers_count', 0)} drivers / {mets.get('controls_count', 0)} controls)")
        with col_e:
            bp = mets.get("best_rf_params", {})
            st.caption(f"Best RF params: {bp}")

        st.markdown("""
        <div class="leakage-note">
        ⚠️ <strong>Leakage Advisory:</strong> Cross-validation AUC may be inflated because
        <code>inter_domain_coupling = 0.0</code> for ALL single-gene controls by construction
        (no domain junction → no DCCM cross-correlation). The model is learning a biologically real signal,
        but treat CV AUC as an upper bound. Validate on truly external sequences not used during MD simulation.
        </div>""", unsafe_allow_html=True)
    else:
        st.info("No `model_metrics.json` found. Run `python enrich_and_train.py` to generate metrics and plots.")

    st.markdown("---")

    # --- Statistical Plots ---
    plot_specs = [
        ("roc_curve_plot.png",          "ROC Curve (Cross-Validated)",           "Receiver Operating Characteristic across stratified folds."),
        ("precision_recall_plot.png",   "Precision-Recall Curve",                "Useful when class imbalance exists; area = Average Precision."),
        ("confusion_matrix_plot.png",   "Confusion Matrix (Aggregated CV Folds)","True/False positive and negative counts across all CV splits."),
        ("feature_importance_plot.png", "Feature Importance (RF + GB Ensemble)", "Combined Gini importance from both ensemble members."),
        ("biophysical_distributions.png","Biophysical Feature Distributions",    "Boxplots of top-4 features comparing benign vs oncogenic cohorts."),
    ]

    for img_file, title, caption_text in plot_specs:
        img_path = os.path.join(OUTPUT_BASE_DIR, img_file)
        if os.path.exists(img_path):
            st.subheader(title)
            st.caption(caption_text)
            st.image(img_path, use_container_width=True)
            st.markdown("---")
        else:
            with st.expander(f"⏳ {title} — not yet generated"):
                st.info(f"Run `python enrich_and_train.py` to generate `{img_file}`.")

    # --- Interactive Feature Importance (Plotly) ---
    if os.path.exists(METRICS_JSON_PATH):
        with open(METRICS_JSON_PATH) as f:
            mets = json.load(f)
        top_feats = mets.get("top_features", {})
        if top_feats:
            st.subheader("🔍 Interactive Feature Importance Explorer")
            fi_df = pd.DataFrame({"Feature": list(top_feats.keys()),
                                  "Importance": list(top_feats.values())}).sort_values("Importance")
            fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation='h',
                            color="Importance", color_continuous_scale="Blues",
                            title="Ensemble Feature Importance (interactive)")
            fig_fi.update_layout(showlegend=False, height=500)
            st.plotly_chart(fig_fi, use_container_width=True)

    # --- Cohort Scatter ---
    st.subheader("🗺️ Cohort Biophysical Scatter")
    feat_x = st.selectbox("X-axis feature", [c for c in df.columns if c not in ["variant_id","protein_name","label","_display_name"]], index=0)
    feat_y = st.selectbox("Y-axis feature", [c for c in df.columns if c not in ["variant_id","protein_name","label","_display_name"]], index=min(1, len(df.columns)-1))

    scatter_df = df.copy()
    scatter_df["Class"] = scatter_df["label"].map({0: "Benign Control", 1: "Oncogenic Driver"})
    hover_col = "protein_name" if "protein_name" in df.columns else "variant_id"
    fig_sc = px.scatter(
        scatter_df, x=feat_x, y=feat_y,
        color="Class",
        hover_name="variant_id",
        hover_data={hover_col: True, "label": False},
        color_discrete_map={"Benign Control": "#21c55d", "Oncogenic Driver": "#ff4b4b"},
        title=f"{feat_x} vs {feat_y} — Cohort Overview",
        opacity=0.8
    )
    fig_sc.update_traces(marker=dict(size=9, line=dict(width=0.5, color='black')))
    st.plotly_chart(fig_sc, use_container_width=True)


# ============================================================
# TAB 3: CLASSIFY NEW VARIANT
# ============================================================
with tab_classify:
    st.header("🤖 Classify a New Protein Variant")
    st.markdown("""
    Enter the two gene names and the full amino acid sequence of the variant you want to classify.
    The model will predict whether it is likely an **oncogenic driver** or a **benign fusion**.
    
    > **Inference mode** uses the saved ensemble model (`outputs/ensemble_model.pkl`).  
    > It does **not** run MD simulation — it estimates biophysical features from ESMFold structure alone.
    """)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        gene_a = st.text_input("Gene A (N-terminus)", placeholder="e.g. ACTN4")
    with col_g2:
        gene_b = st.text_input("Gene B (C-terminus)", placeholder="e.g. ACTN1")

    sequence = st.text_area("Amino Acid Sequence (single-letter code)", height=180,
                            placeholder="MAQIYNFNYGE...")
    run_classify = st.button("🔬 Run Classification", type="primary")

    if run_classify:
        if not gene_a or not gene_b or not sequence:
            st.error("Please fill in Gene A, Gene B, and the sequence.")
        elif not os.path.exists(ENSEMBLE_MODEL_PATH):
            st.error(f"Ensemble model not found at `{ENSEMBLE_MODEL_PATH}`. Run `python enrich_and_train.py` first.")
        else:
            with st.spinner("Running lightweight inference (ESMFold fold → feature extraction)..."):
                import sys, subprocess, tempfile
                # Write sequence to temp FASTA and call predict.py
                variant_id_new = f"{gene_a.upper()}-{gene_b.upper()}"
                result_placeholder = st.empty()

                # Call predict.py as a subprocess
                predict_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "predict.py")
                if os.path.exists(predict_script):
                    result = subprocess.run(
                        [sys.executable, predict_script,
                         "--gene_a", gene_a.upper(),
                         "--gene_b", gene_b.upper(),
                         "--sequence", sequence.strip()],
                        capture_output=True, text=True, timeout=300,
                        cwd=os.path.dirname(os.path.abspath(__file__))
                    )
                    if result.returncode == 0:
                        output_lines = result.stdout.strip().split("\n")
                        # Parse last JSON block from output
                        json_str = None
                        for line in reversed(output_lines):
                            if line.strip().startswith("{"):
                                json_str = line.strip()
                                break
                        if json_str:
                            try:
                                pred_result = json.loads(json_str)
                                prob = pred_result.get("oncogenic_probability", 0.5)
                                pred_label = pred_result.get("prediction", "Unknown")

                                if pred_label == "ONCOGENIC_DRIVER":
                                    result_placeholder.error(f"🚨 **{variant_id_new}** — Predicted: **ONCOGENIC DRIVER**  \nOncogenic Probability: `{prob:.3f}`")
                                else:
                                    result_placeholder.success(f"✅ **{variant_id_new}** — Predicted: **BENIGN CONTROL**  \nOncogenic Probability: `{prob:.3f}`")

                                # Show confidence bar
                                fig_prob = go.Figure(go.Bar(
                                    x=[prob, 1 - prob],
                                    y=["Oncogenic", "Benign"],
                                    orientation='h',
                                    marker_color=["#ff4b4b", "#21c55d"]
                                ))
                                fig_prob.update_layout(title="Prediction Confidence", height=200,
                                                       xaxis=dict(range=[0, 1]))
                                st.plotly_chart(fig_prob, use_container_width=True)

                                # Feature table
                                if "features" in pred_result:
                                    feat_df = pd.DataFrame.from_dict(pred_result["features"], orient='index', columns=["Value"])
                                    feat_df.index.name = "Feature"
                                    st.subheader("Extracted Feature Vector")
                                    st.dataframe(feat_df.style.format("{:.4f}"), use_container_width=True)
                            except json.JSONDecodeError:
                                st.code(result.stdout)
                        else:
                            st.code(result.stdout)
                    else:
                        st.error("predict.py returned an error:")
                        st.code(result.stderr)
                else:
                    st.warning("`predict.py` not found. Run the setup to generate it, or use `python predict.py` from the terminal.")

    st.markdown("---")
    st.markdown("""
    ### 🔄 Training vs Inference — Quick Reference

    | Mode | Command | What it does |
    |------|---------|--------------|
    | **Full Training Run** | `python main.py` | MD simulation → feature extraction → master_dataset.csv |
    | **Enrich + Retrain** | `python enrich_and_train.py` | Add pLDDT + protein names → retrain ensemble → new plots |
    | **Inference Only** | `python predict.py --gene_a X --gene_b Y --sequence ...` | ESMFold fold → feature estimate → classify with saved model |
    | **Dashboard** | `python -m streamlit run app.py` | This app |

    ### 📈 Ways to Expand the Model
    1. **More data** — run `python main.py` on additional fusion genes (COSMIC, FusionGDB, CCLE)
    2. **External validation set** — hold out 20 proteins before any training; report those AUC separately  
    3. **Fix leakage** — compute DCCM for controls using their midpoint as a synthetic junction; removes `inter_domain_coupling = 0` for controls  
    4. **Add sequence features** — ESM-2 embeddings, disorder prediction (IUPred), PTM sites  
    5. **Add expression context** — GTEx tissue-specific expression delta for A vs B  
    6. **Active learning** — rank un-simulated fusions by uncertainty; prioritize for next MD batch  
    """)
