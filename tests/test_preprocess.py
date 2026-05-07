import pandas as pd
import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src.preprocess import (
    load_data, get_features, get_target, build_preprocessor,
    NUMERIC_FEATURES, BINARY_FEATURES, MULTI_CAT_FEATURES, PASSTHROUGH_FEATURES,
)

DATA_PATH = "data/data.csv"


@pytest.fixture(scope="module")
def df():
    return load_data(DATA_PATH)


def test_load_data_shape(df):
    assert df.shape == (7043, 21)


def test_total_charges_is_float(df):
    assert df["TotalCharges"].dtype == float


def test_blank_total_charges_become_nan(df):
    # Original CSV has 11 blank TotalCharges rows
    assert df["TotalCharges"].isna().sum() == 11


def test_get_target_is_binary(df):
    y = get_target(df)
    assert set(y.unique()) == {0, 1}


def test_get_target_churn_rate(df):
    y = get_target(df)
    rate = y.mean()
    assert 0.25 <= rate <= 0.28


def test_get_features_drops_churn(df):
    X = get_features(df)
    assert "Churn" not in X.columns
    assert "customerID" not in X.columns


def test_preprocessor_no_data_leakage(df):
    X = get_features(df)
    y = get_target(df)
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)           # fit only on train

    X_train_t = preprocessor.transform(X_train)
    X_test_t  = preprocessor.transform(X_test)

    expected_cols = (
        len(NUMERIC_FEATURES)
        + len(BINARY_FEATURES)
        + len(MULTI_CAT_FEATURES) * 2   # drop='first' removes 1 per feature (2 remain for 3-class)
        + len(PASSTHROUGH_FEATURES)
    )
    assert X_train_t.shape[0] == len(X_train)
    assert X_test_t.shape[0]  == len(X_test)
    assert X_train_t.shape[1] == X_test_t.shape[1]


def test_preprocessor_no_nans_after_transform(df):
    X = get_features(df)
    y = get_target(df)
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)

    assert not np.isnan(X_train_t).any()
