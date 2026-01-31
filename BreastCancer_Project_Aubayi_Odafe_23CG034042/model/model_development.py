# model/model_development.py
# ============================================================
# Breast Cancer Prediction System - Model Development (FIXED SAVE)
# Saves model to: <project_root>/model/breast_cancer_model.pkl
# ============================================================

import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


# ----------------------------
# CONFIG (5 allowed features)
# ----------------------------
SELECTED_FEATURES = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "concavity_mean",
]

FEATURE_NAME_MAP = {
    "mean radius": "radius_mean",
    "mean texture": "texture_mean",
    "mean perimeter": "perimeter_mean",
    "mean area": "area_mean",
    "mean smoothness": "smoothness_mean",
    "mean compactness": "compactness_mean",
    "mean concavity": "concavity_mean",
    "mean symmetry": "symmetry_mean",
}


def get_model_path() -> str:
    """
    Always save to the same place:
    <project_root>/model/breast_cancer_model.pkl

    Works even if you run the script from another directory.
    """
    # This file is in <project_root>/model/model_development.py
    model_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(model_dir, exist_ok=True)
    return os.path.join(model_dir, "breast_cancer_model.pkl")


def load_and_prepare_data():
    data = load_breast_cancer()

    X_full = pd.DataFrame(data.data, columns=data.feature_names)

    # keep only the allowed "mean ..." set, map to rubric names
    allowed_mean_features = list(FEATURE_NAME_MAP.keys())
    X_mean = X_full[allowed_mean_features].rename(columns=FEATURE_NAME_MAP)

    # choose exactly 5 inputs
    X = X_mean[SELECTED_FEATURES].copy()

    # target: 0=malignant, 1=benign in sklearn
    y_raw = pd.Series(data.target).map({0: "Malignant", 1: "Benign"})

    # encode target variable (rubric)
    le = LabelEncoder()
    y = pd.Series(le.fit_transform(y_raw))
    label_mapping = {int(i): cls for i, cls in enumerate(le.classes_)}

    return X, y, label_mapping


def build_pipeline() -> Pipeline:
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42)),
    ])


def main():
    print("=== Breast Cancer Model Development (SVM) ===")

    # Show where script is running and where it will save
    model_path = get_model_path()
    print("Working directory:", os.getcwd())
    print("Script location   :", os.path.abspath(__file__))
    print("Will save model to :", model_path)

    try:
        X, y, label_mapping = load_and_prepare_data()

        missing_count = int(X.isna().sum().sum())
        print(f"Missing values in X (before impute): {missing_count}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        print("\n=== Evaluation Metrics ===")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")

        print("\n=== Classification Report ===")
        print(classification_report(y_test, y_pred, zero_division=0))

        payload = {
            "pipeline": pipeline,
            "selected_features": SELECTED_FEATURES,
            "label_mapping": label_mapping,
            "note": "Educational use only. Not a medical diagnostic tool."
        }

        # Save
        joblib.dump(payload, model_path)

        # Confirm created
        if not os.path.exists(model_path):
            raise RuntimeError("joblib.dump finished but file still not found. Check permissions/path.")

        print("\n✅ Model saved successfully.")
        print("File exists:", os.path.exists(model_path), "| Size (bytes):", os.path.getsize(model_path))

        # Reload demo (no retraining)
        loaded = joblib.load(model_path)
        sample = X_test.iloc[[0]]
        pred = int(loaded["pipeline"].predict(sample)[0])
        print("\n=== Reload Test (No Retraining) ===")
        print("Sample input:", sample.to_dict(orient="records")[0])
        print("Prediction:", loaded["label_mapping"][pred])

    except Exception as e:
        print("\n❌ ERROR: Model was NOT saved.")
        print("Reason:", repr(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
