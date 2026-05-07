import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, classification_report
from xgboost import XGBClassifier

from src.preprocess import load_data, get_features, get_target, build_preprocessor

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "data.csv")


def build_lr_pipeline() -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )),
    ])


def build_xgb_pipeline() -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", XGBClassifier(
            scale_pos_weight=3,   # ~ratio of negatives to positives for imbalance
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="auc",
            random_state=42,
            verbosity=0,
        )),
    ])


def evaluate(name: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    f1  = f1_score(y_test, y_pred)
    print(f"\n{'='*50}")
    print(f"{name}")
    print(f"  ROC-AUC : {auc:.4f}")
    print(f"  F1-score: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    return auc, f1


def train(data_path: str = DATA_PATH, models_dir: str = MODELS_DIR):
    df = load_data(data_path)
    X  = get_features(df)
    y  = get_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")
    print(f"Churn rate — train: {y_train.mean():.3f}  test: {y_test.mean():.3f}")

    # --- Baseline: Logistic Regression ---
    lr_pipeline = build_lr_pipeline()
    lr_pipeline.fit(X_train, y_train)
    evaluate("Logistic Regression (baseline)", lr_pipeline, X_test, y_test)

    # --- Main model: XGBoost ---
    xgb_pipeline = build_xgb_pipeline()
    xgb_pipeline.fit(X_train, y_train)
    evaluate("XGBoost", xgb_pipeline, X_test, y_test)

    # --- Save both models ---
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(lr_pipeline,  os.path.join(models_dir, "logistic_regression.pkl"))
    joblib.dump(xgb_pipeline, os.path.join(models_dir, "xgboost.pkl"))
    print(f"\nModels saved to {models_dir}/")


if __name__ == "__main__":
    train()
