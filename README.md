# Customer Churn Prediction
## Problem
Customers who cancel a telecom service (churn) cost the company revenue. Identifying likely churners early lets the company send retention offers to the right people.

## Dataset
Telco Customer Churn dataset (Kaggle): 7,043 customers with demographics, services subscribed, contract type, billing details, and a churn label. About 26% of customers churned.

End-to-end churn scoring pipeline using **XGBoost** (`scale_pos_weight=2.77`) on the Telco Customer Churn dataset.
 Live Demo:https://manasvi015-telco-costumer-churn-app-et5xah.streamlit.app/
 ![App screenshot](reports/app_screenshot.png)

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
