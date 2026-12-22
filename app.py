import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telco Churn Predictor", layout="wide")
st.title("Telco Customer Churn Predictor")

meta_path = Path("models/xgb_churn_meta.json")
model_path = Path("models/xgb_churn_weighted.joblib")

meta = json.loads(meta_path.read_text(encoding="utf-8"))
pipe = joblib.load(model_path)
threshold = float(meta.get("threshold", 0.25))
num_cols = meta["num_cols"]
cat_cols = meta["cat_cols"]

st.caption(f"Decision threshold: {threshold:.2f} (OOF F2-optimized)")

tab_single, tab_batch, tab_shap = st.tabs(["Single Customer", "Batch CSV", "SHAP Summary"])

with tab_single:
    csv_files = sorted(Path("data").glob("*.csv"))
    ref_df = pd.read_csv(csv_files[0]) if csv_files else pd.DataFrame()
    inputs = {}
    cols = st.columns(2)
    for i, c in enumerate(num_cols):
        default_val = float(pd.to_numeric(ref_df[c], errors="coerce").median()) if c in ref_df else 0.0
        inputs[c] = cols[i % 2].number_input(c, value=default_val)
    for i, c in enumerate(cat_cols):
        opts = sorted(ref_df[c].astype(str).dropna().unique().tolist()) if c in ref_df else ["No", "Yes"]
        inputs[c] = cols[i % 2].selectbox(c, options=opts)

    if st.button("Predict Churn"):
        row = pd.DataFrame([inputs])
        for c in num_cols:
            row[c] = pd.to_numeric(row[c], errors="coerce")
        for c in cat_cols:
            row[c] = row[c].astype(str)
        proba = float(pipe.predict_proba(row)[0, 1])
        pred = int(proba >= threshold)
        st.metric("Churn Probability", f"{proba:.2%}")
        st.write("Prediction:", "High Risk (Churn)" if pred else "Low Risk (Retain)")

with tab_batch:
    uploaded = st.file_uploader("Upload Telco CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        X = df[num_cols + cat_cols].copy()
        for c in cat_cols:
            X[c] = X[c].astype(str)
        proba = pipe.predict_proba(X)[:, 1]
        out = pd.DataFrame({
            "customerID": df["customerID"] if "customerID" in df.columns else range(len(df)),
            "churn_probability": proba.round(4),
            "churn_prediction": (proba >= threshold).astype(int),
            "threshold_used": threshold,
        })
        st.dataframe(out.head(25), use_container_width=True)
        st.download_button("Download predictions.csv", out.to_csv(index=False), "predictions.csv", "text/csv")

with tab_shap:
    shap_img = Path("reports/shap_summary.png")
    if shap_img.exists():
        st.image(str(shap_img), caption="Global SHAP Summary", use_container_width=True)
    else:
        st.info("Run the SHAP script first to generate reports/shap_summary.png.")
