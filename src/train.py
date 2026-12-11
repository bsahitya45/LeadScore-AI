"""Train and evaluate the lead conversion model."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "enquiries.csv"
MODEL_PATH = ROOT / "models" / "lead_scoring_model.joblib"
REPORT_PATH = ROOT / "reports" / "metrics.json"
TARGET = "joined"
ID_COL = "enquiry_id"
NUMERIC = ["response_time_hours", "followups", "demo_attended"]
CATEGORICAL = ["course", "source", "location", "budget_fit", "urgency"]
FEATURES = NUMERIC + CATEGORICAL

def build_pipeline():
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric_pipe, NUMERIC), ("cat", categorical_pipe, CATEGORICAL)])
    return Pipeline([("preprocessor", prep), ("model", LogisticRegression(max_iter=1500, random_state=42))])

def main():
    df = pd.read_csv(DATA_PATH)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.20, random_state=42, stratify=y)
    model = build_pipeline()
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    # 0.50 threshold is fixed before evaluating the held-out test set.
    predictions = (probabilities >= .50).astype(int)
    metrics = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
        "threshold": 0.50,
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "confusion_matrix_labels": ["not_joined", "joined"],
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "cost_per_100_requests_usd": 0.0,
        "cost_note": "Local CPU inference has no per-request API fee; excludes electricity, hosting, and maintenance."
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": model, "features": FEATURES, "numeric": NUMERIC, "categorical": CATEGORICAL}, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(metrics, indent=2))
    # Save 20 unseen test examples for a reproducible manual evaluation set.
    sample = X_test.head(20).copy()
    sample["actual_joined"] = y_test.loc[sample.index].values
    sample["predicted_probability"] = probabilities[:len(sample)].round(4)
    sample["predicted_joined"] = predictions[:len(sample)]
    sample.to_csv(ROOT / "data" / "test_cases.csv", index=False)
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))
    print(f"Model saved: {MODEL_PATH}")

if __name__ == "__main__":
    main()
