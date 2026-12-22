# Customer Churn Prediction

End-to-end churn scoring pipeline using **XGBoost** (`scale_pos_weight=2.77`) on the Telco Customer Churn dataset.

## Decision Threshold & Business Rationale
We selected the decision threshold (**0.25**) using **5-fold out-of-fold (OOF) cross-validation** on the training split to maximize **F2** (avoiding test-set leakage), because missing a churning customer costs more than sending a retention offer to a non-churner.

## Holdout Test Metrics
- ROC-AUC: 0.8599
- Precision: 0.4149
- Recall: 0.9410
- F1: 0.5759
- F2: 0.7506

## Next Step
Run `python main.py` to load `models/xgb_churn_weighted.joblib` and `models/xgb_churn_meta.json` for batch scoring.
