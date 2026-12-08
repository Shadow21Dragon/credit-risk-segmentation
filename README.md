# Credit Risk: Default Prediction + Customer Segmentation

Predicts which borrowers are likely to default and segments customers into risk groups.

**Data:** German Credit (1,000 loan applicants, `good`/`bad` credit label) from OpenML, loaded with `sklearn.datasets.fetch_openml("credit-g")`.

## Method
- Stratified 80/20 train/test split
- Models: logistic regression (interpretable baseline) and a depth-4 decision tree, both with class weighting since `bad` credit is the minority class
- Metrics: ROC AUC, confusion matrix, precision/recall for the default class
- Driver analysis: logistic coefficients and tree feature importances
- Segmentation: K-Means on scaled numeric features, k picked by silhouette score; default rate and profile per segment

## Run
```bash
pip install -r requirements.txt
python credit_risk.py
```

For a synthetic smoke test only:
```bash
python credit_risk.py --synthetic
```
**Do not report synthetic smoke-test metrics as real model results.**

## Results
Add the real-data AUC for both models, confusion matrices, top risk drivers, selected cluster count, silhouette scores, and segment profile after running the project. Do not invent or pre-fill results.

## Limitations
- Small dataset (1,000 rows), single split (cross-validation would be more reliable)
- Accuracy alone is misleading with class imbalance; the cost of a missed default is higher than a wrongly declined applicant, so the threshold should be tuned
- Public benchmark data, not real portfolio data
