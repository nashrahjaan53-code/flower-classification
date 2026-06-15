import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

st.set_page_config(page_title="Flower Classification", page_icon="🌸", layout="wide")

st.title("🌸 Flower Classification — Boosting Models")
st.markdown(
    "Comparing **XGBoost**, **LightGBM**, and **CatBoost** on a 5-class flower image dataset "
    "(daisy · dandelion · rose · sunflower · tulip)."
)

# ── Model Comparison ─────────────────────────────────────────────────────────
st.write("### 📊 Model Comparison")
results_path = "model/results_summary.csv"
if os.path.exists(results_path):
    df_results = pd.read_csv(results_path)
    st.dataframe(df_results, use_container_width=True)

    best = df_results.loc[df_results["Accuracy"].idxmax()]
    st.success(f"🏆 Best model: **{best['Model']}** — Accuracy: {best['Accuracy']:.4f}  |  F1: {best['F1']:.4f}  |  ROC-AUC: {best['ROC-AUC']:.4f}")
else:
    st.warning("Results not found. Run `notebook/flower_classification.py` first.")

# ── ROC Curves ────────────────────────────────────────────────────────────────
st.write("### 📈 ROC Curves")
roc_path = "model/roc_curves.png"
if os.path.exists(roc_path):
    st.image(roc_path, use_container_width=True)
else:
    st.info("ROC curve image not found.")

# ── Confusion Matrices ───────────────────────────────────────────────────────
st.write("### 🔢 Confusion Matrices")
cm_path = "model/confusion_matrices.png"
if os.path.exists(cm_path):
    st.image(cm_path, use_container_width=True)
else:
    st.info("Confusion matrix image not found.")

# ── Upload & Predict ──────────────────────────────────────────────────────────
st.write("### 🔮 Predict on Your Own Image")
uploaded = st.file_uploader("Upload a flower image (jpg/png)", type=["jpg", "jpeg", "png"])

CLASS_NAMES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]

if uploaded is not None:
    from PIL import Image
    img = Image.open(uploaded).convert("RGB").resize((32, 32))
    st.image(img, caption="Uploaded image (resized to 32×32)", width=200)

    arr = np.array(img, dtype=np.float32) / 255.0
    flat = arr.reshape(1, -1)

    scaler_path = "model/scaler.pkl"
    pca_path = "model/pca.pkl"
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        flat = scaler.transform(flat)
    if os.path.exists(pca_path):
        pca = joblib.load(pca_path)
        flat = pca.transform(flat)

    model_files = {
        "XGBoost":  "model/xgboost_model.pkl",
        "LightGBM": "model/lightgbm_model.pkl",
        "CatBoost": "model/catboost_model.pkl",
    }

    cols = st.columns(len(model_files))
    for col, (name, path) in zip(cols, model_files.items()):
        if os.path.exists(path):
            model = joblib.load(path)
            pred = int(np.asarray(model.predict(flat)).flatten()[0])
            probs = model.predict_proba(flat)[0]
            confidence = max(probs) * 100
            col.metric(label=name, value=CLASS_NAMES[pred], delta=f"{confidence:.1f}% conf")
        else:
            col.warning(f"{name} model not found.")
