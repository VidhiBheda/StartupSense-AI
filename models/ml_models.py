"""
models/ml_models.py - Machine Learning Engine
Logistic Regression, Random Forest, KNN, K-Means, Multi-Linear Regression
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score,
)
from utils.helpers import prepare_features, FEATURE_COLS

MODEL_DIR = "models/saved"
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────
# Model persistence helpers
# ─────────────────────────────────────────

def _path(name): return os.path.join(MODEL_DIR, f"{name}.pkl")


def _save(obj, name): joblib.dump(obj, _path(name))


def _load(name):
    p = _path(name)
    return joblib.load(p) if os.path.exists(p) else None


# ─────────────────────────────────────────
# Training pipeline
# ─────────────────────────────────────────

def train_all_models(df: pd.DataFrame) -> dict:
    """
    Train LR, RF, KNN classifiers and KMeans clusterer.
    Returns a dict with metrics for each model.
    """
    X, y, feats = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    _save(scaler, "scaler")
    _save(feats, "feature_names")

    results = {}

    # ── Logistic Regression ──
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_s, y_train)
    _save(lr, "logistic_regression")
    y_pred_lr = lr.predict(X_test_s)
    results["Logistic Regression"] = _eval(y_test, y_pred_lr, lr.predict_proba(X_test_s)[:,1])

    # ── Random Forest ──
    rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)           # tree models don't need scaling
    _save(rf, "random_forest")
    y_pred_rf = rf.predict(X_test)
    results["Random Forest"] = _eval(y_test, y_pred_rf, rf.predict_proba(X_test)[:,1])
    results["Random Forest"]["importances"] = rf.feature_importances_

    # ── KNN ──
    knn = KNeighborsClassifier(n_neighbors=7)
    knn.fit(X_train_s, y_train)
    _save(knn, "knn")
    y_pred_knn = knn.predict(X_test_s)
    results["KNN"] = _eval(y_test, y_pred_knn, knn.predict_proba(X_test_s)[:,1])

    # ── K-Means clustering ──
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    km.fit(X_train_s)
    _save(km, "kmeans")
    results["KMeans"] = {"clusters": 4, "inertia": round(km.inertia_, 2)}

    return results


def _eval(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred) * 100, 2),
        "roc_auc":  round(roc_auc_score(y_true, y_prob) * 100, 2),
        "report":   classification_report(y_true, y_pred, output_dict=True),
        "cm":       confusion_matrix(y_true, y_pred).tolist(),
    }


# ─────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────

def models_trained() -> bool:
    return all(os.path.exists(_path(n)) for n in
               ["logistic_regression", "random_forest", "knn", "scaler", "feature_names"])


def predict_failure(input_dict: dict, model_name: str = "Random Forest") -> dict:
    """
    Returns failure_prob, success_prob, risk_level, cluster.
    input_dict keys must match FEATURE_COLS.
    """
    feats = _load("feature_names")
    scaler = _load("scaler")
    if feats is None or scaler is None:
        return {}

    row = pd.DataFrame([[input_dict.get(f, 0) for f in feats]], columns=feats)
    row_s = scaler.transform(row)

    model_map = {
        "Logistic Regression": ("logistic_regression", True),
        "Random Forest":       ("random_forest", False),
        "KNN":                 ("knn", True),
    }
    fname, needs_scale = model_map.get(model_name, ("random_forest", False))
    model = _load(fname)
    if model is None:
        return {}

    X_in = row_s if needs_scale else row
    # ensure DataFrame with feature names for tree models
    if not needs_scale:
        X_in = pd.DataFrame(row.values, columns=feats)
    prob_fail = round(model.predict_proba(X_in)[0][1] * 100, 1)
    prob_succ = round(100 - prob_fail, 1)
    risk = "Low" if prob_fail < 35 else "Medium" if prob_fail < 65 else "High"

    # Cluster label
    km = _load("kmeans")
    cluster = int(km.predict(row_s)[0]) if km else -1

    # Feature importances (RF only)
    importances = None
    if model_name == "Random Forest":
        importances = dict(zip(feats, model.feature_importances_))

    return {
        "failure_prob": prob_fail,
        "success_prob": prob_succ,
        "risk_level": risk,
        "cluster": cluster,
        "importances": importances,
    }


def get_feature_importance(model_name="Random Forest") -> dict | None:
    feats = _load("feature_names")
    if model_name == "Random Forest":
        rf = _load("random_forest")
        if rf and feats:
            return dict(zip(feats, rf.feature_importances_))
    elif model_name == "Logistic Regression":
        lr = _load("logistic_regression")
        if lr and feats:
            return dict(zip(feats, np.abs(lr.coef_[0])))
    return None


# ─────────────────────────────────────────
# Growth Prediction (Multi-Linear Regression)
# ─────────────────────────────────────────

def train_growth_model(df: pd.DataFrame):
    """Train revenue growth predictor using startup age as proxy time."""
    valid = df[["Age_of_Startup_Years", "Revenue_Growth_Rate_Pct",
                "Total_Funding_USD_Millions", "Team_Size"]].dropna()
    X = valid[["Age_of_Startup_Years", "Total_Funding_USD_Millions", "Team_Size"]]
    y = valid["Revenue_Growth_Rate_Pct"]
    model = LinearRegression()
    model.fit(X, y)
    _save(model, "growth_model")
    return model


def predict_growth(current_age: int, funding: float, team_size: int,
                   years_ahead: int = 5) -> pd.DataFrame:
    model = _load("growth_model")
    if model is None:
        return pd.DataFrame()

    rows = []
    for i in range(1, years_ahead + 1):
        age = current_age + i
        X_pred = pd.DataFrame([[age, funding, team_size]],
                               columns=["Age_of_Startup_Years",
                                        "Total_Funding_USD_Millions", "Team_Size"])
        growth = model.predict(X_pred)[0]
        rows.append({"Year": f"Y+{i}", "Predicted_Growth_Rate_Pct": round(growth, 2)})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────
# Cluster labelling
# ─────────────────────────────────────────

CLUSTER_LABELS = {
    0: "💡 Early-Stage Risk",
    1: "🚀 Growth Champion",
    2: "⚠️ Struggling",
    3: "💎 Mature & Stable",
}


def cluster_label(idx: int) -> str:
    return CLUSTER_LABELS.get(idx, f"Cluster {idx}")
