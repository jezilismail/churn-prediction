import os
import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from src.preprocess import load_data, get_features, get_target
from src.train import build_lr_pipeline, build_xgb_pipeline

DATA_PATH  = "data/data.csv"
MODELS_DIR = "models"


@pytest.fixture(scope="module")
def train_test_data():
    df = load_data(DATA_PATH)
    X, y = get_features(df), get_target(df)
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def test_lr_pipeline_is_pipeline():
    assert isinstance(build_lr_pipeline(), Pipeline)


def test_xgb_pipeline_is_pipeline():
    assert isinstance(build_xgb_pipeline(), Pipeline)


def test_lr_fit_predict(train_test_data):
    X_train, X_test, y_train, y_test = train_test_data
    pipe = build_lr_pipeline()
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    assert set(preds).issubset({0, 1})
    assert len(preds) == len(y_test)


def test_xgb_fit_predict(train_test_data):
    X_train, X_test, y_train, y_test = train_test_data
    pipe = build_xgb_pipeline()
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    assert set(preds).issubset({0, 1})
    assert len(preds) == len(y_test)


def test_saved_models_exist():
    assert os.path.exists(os.path.join(MODELS_DIR, "logistic_regression.pkl"))
    assert os.path.exists(os.path.join(MODELS_DIR, "xgboost.pkl"))


def test_saved_xgb_roc_auc(train_test_data):
    from sklearn.metrics import roc_auc_score
    _, X_test, _, y_test = train_test_data
    pipe = joblib.load(os.path.join(MODELS_DIR, "xgboost.pkl"))
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    assert auc >= 0.82, f"XGBoost ROC-AUC dropped to {auc:.4f}"
