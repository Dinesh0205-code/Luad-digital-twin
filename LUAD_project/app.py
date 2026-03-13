import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ────────────────────────────────────────────────────────────────
# Page Config
# ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LUAD Digital Twin",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 Digital Twin for Lung Cancer Treatment")
st.markdown("""
Predict patient survival outcome from **clinical features** and **RNA-seq Gene Expression** (PCA components)
using models trained on [TCGA-LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD) data.
""")

# ────────────────────────────────────────────────────────────────
# Load Model + Exact Feature List (as saved by train_models.py)
# ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model_path = "models/best_model.pkl"
    features_path = "models/feature_names.pkl"
    model, features = None, []
    if os.path.exists(model_path):
        model = joblib.load(model_path)
    if os.path.exists(features_path):
        features = joblib.load(features_path)
    return model, features

model, feature_names = load_artifacts()

if model is None or not feature_names:
    st.error("Model or feature names not found. Please run: `python src/train_models.py` first.")
    st.stop()

# ────────────────────────────────────────────────────────────────
# Sidebar: Patient Feature Inputs
# ────────────────────────────────────────────────────────────────
st.sidebar.header("Patient Feature Input")
input_data = {}

clinical_features = [f for f in feature_names if not f.startswith("PC")]
pca_features      = [f for f in feature_names if f.startswith("PC")]

st.sidebar.subheader("Clinical & Biospecimen Data")
for feat in clinical_features:
    display = feat.split(".")[-1].replace("_", " ").title()
    # Boolean dummies (one-hot encoded) → checkbox
    if any(feat.endswith(f"_{v}") for v in ["True", "False", "Male", "Female", "Dead", "Alive",
                                              "Tumor", "Normal", "Primary", "Yes", "No"]) or \
       feat.count("_") >= 2:
        input_data[feat] = int(st.sidebar.checkbox(display, value=False))
    else:
        input_data[feat] = st.sidebar.number_input(display, value=0.0, format="%.4f")

st.sidebar.subheader("Genomic PCA Components (Top 10)")
for i in range(1, min(11, len(pca_features) + 1)):
    feat = f"PC{i}"
    if feat in feature_names:
        input_data[feat] = st.sidebar.slider(f"PC{i}", -10.0, 10.0, 0.0, step=0.01)

# Fill remaining PCs (PC11-PC50) with 0
for feat in pca_features:
    if feat not in input_data:
        input_data[feat] = 0.0

# ────────────────────────────────────────────────────────────────
# Build Input Vector in the EXACT order the model was trained on
# ────────────────────────────────────────────────────────────────
input_vector = pd.DataFrame([[input_data.get(f, 0.0) for f in feature_names]], columns=feature_names)

# ────────────────────────────────────────────────────────────────
# Main Layout
# ────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Survival Prediction")

    if st.button("Generate Prediction", type="primary"):
        prediction = model.predict(input_vector)[0]
        proba = model.predict_proba(input_vector)[0] if hasattr(model, "predict_proba") else None

        if prediction == 1:
            st.error("**Prediction: High Mortality Risk (Dead)**")
        else:
            st.success("**Prediction: Lower Mortality Risk (Alive)**")

        if proba is not None:
            mortality_prob = proba[1]
            alive_prob     = proba[0]
            st.markdown(f"**Mortality Probability:** `{mortality_prob:.2%}`")
            st.progress(float(mortality_prob))

            metric_col1, metric_col2 = st.columns(2)
            metric_col1.metric("P(Alive)", f"{alive_prob:.2%}")
            metric_col2.metric("P(Dead)", f"{mortality_prob:.2%}")

    with st.expander("View Constructed Input Vector"):
        st.dataframe(input_vector, use_container_width=True)

with col2:
    st.subheader("Global Feature Importance (Random Forest)")
    fi_path = "outputs/feature_importance.png"
    if os.path.exists(fi_path):
        st.image(fi_path, use_column_width=True)
    else:
        st.info("Feature importance plot not found. Please re-run training.")

# ────────────────────────────────────────────────────────────────
# Model Info Panel
# ────────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("About This Model"):
    st.markdown(f"""
| Property | Detail |
|---|---|
| **Model Type** | `{type(model).__name__}` |
| **Features Count** | `{len(feature_names)}` |
| **Clinical Features** | `{len(clinical_features)}` |
| **Genomic PCA Components** | `{len(pca_features)}` |
| **Training Data** | TCGA-LUAD (755 patients) |
| **Target** | Survival Status (Dead vs Alive) |
    """)

st.caption("Developed for TCGA-LUAD Digital Twin Research · LUAD_project")
