"""Credit default prediction + customer segmentation (German Credit dataset).

    python credit_risk.py              # real data via OpenML (needs internet)
    python credit_risk.py --synthetic  # smoke-test only; NEVER report these numbers
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, classification_report, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def load(synthetic=False):
    if synthetic:
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=1000, n_features=6, n_informative=4, weights=[0.7], random_state=0)
        df = pd.DataFrame(X, columns=[f"num{i}" for i in range(6)])
        df["housing"] = np.random.default_rng(0).choice(["own", "rent", "free"], len(df))
        return df, pd.Series(y, name="default")
    from sklearn.datasets import fetch_openml
    d = fetch_openml("credit-g", version=1, as_frame=True)
    return d.data, (d.target == "bad").astype(int).rename("default")   # 1 = bad credit risk


def feature_names(pre):
    return list(pre.get_feature_names_out())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    X, y = load(a.synthetic)
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Rows: {len(X)}, default rate: {y.mean():.1%}")

    models = {"logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
              "decision_tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42)}
    fitted = {}
    for name, m in models.items():
        pipe = Pipeline([("pre", pre), ("m", m)]).fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        print(f"\n== {name} ==  AUC = {roc_auc_score(yte, proba):.3f}")
        print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(yte, pred))
        print(classification_report(yte, pred, digits=3))
        fitted[name] = pipe

    # What drives default? (logistic coefficients, tree importances)
    names = feature_names(fitted["logistic_regression"].named_steps["pre"])
    coef = pd.Series(fitted["logistic_regression"].named_steps["m"].coef_[0], index=names).sort_values()
    print("\nTop factors raising default risk (logistic):\n", coef.tail(5)[::-1].round(3))
    print("Top factors lowering default risk (logistic):\n", coef.head(5).round(3))
    imp = pd.Series(fitted["decision_tree"].named_steps["m"].feature_importances_, index=names).sort_values(ascending=False)
    print("\nTree feature importances:\n", imp.head(5).round(3))

    # Segmentation: K-Means on scaled numeric features, k chosen by silhouette
    Z = StandardScaler().fit_transform(X[num])
    scores = {k: silhouette_score(Z, KMeans(k, n_init=10, random_state=42).fit_predict(Z)) for k in range(2, 8)}
    k = max(scores, key=scores.get)
    print(f"\nSilhouette by k: { {kk: round(v, 3) for kk, v in scores.items()} } -> k={k}")
    seg = pd.Series(KMeans(k, n_init=10, random_state=42).fit_predict(Z), name="segment", index=X.index)
    summary = pd.concat([X[num], y, seg], axis=1).groupby("segment").agg(
        customers=("default", "size"), default_rate=("default", "mean"), **{f"avg_{c}": (c, "mean") for c in num[:3]})
    print("\nSegment profile:\n", summary.round(3).to_string())
    summary.to_csv("segments.csv")


if __name__ == "__main__":
    main()
