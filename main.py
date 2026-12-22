import argparse
import json
from pathlib import Path
import joblib
import pandas as pd


def load_artifacts(models_dir: Path):
    pipeline = joblib.load(models_dir / "xgb_churn_weighted.joblib")
    meta = json.loads((models_dir / "xgb_churn_meta.json").read_text(encoding="utf-8"))
    return pipeline, meta


def prepare_features(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    work = df.copy()
    if "TotalCharges" in work.columns:
        work["TotalCharges"] = pd.to_numeric(work["TotalCharges"], errors="coerce").fillna(0.0)
    feature_cols = [c for c in [*num_cols, *cat_cols] if c in work.columns]
    return work[feature_cols]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customer churn probabilities.")
    parser.add_argument("--input", type=Path, required=True, help="Path to input CSV")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"), help="Path to output CSV")
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="Directory with saved artifacts")
    args = parser.parse_args()

    pipeline, meta = load_artifacts(args.models_dir)
    threshold = float(meta["threshold"])
    raw_df = pd.read_csv(args.input)
    X = prepare_features(raw_df, meta["num_cols"], meta["cat_cols"])

    churn_proba = pipeline.predict_proba(X)[:, 1]
    churn_pred = (churn_proba >= threshold).astype(int)

    out_df = pd.DataFrame({
        "customerID": raw_df["customerID"] if "customerID" in raw_df.columns else range(len(raw_df)),
        "churn_probability": churn_proba.round(4),
        "churn_prediction": churn_pred,
        "threshold_used": threshold,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"Scored {len(out_df)} rows at threshold={threshold:.2f} -> {args.output}")


if __name__ == "__main__":
    main()
