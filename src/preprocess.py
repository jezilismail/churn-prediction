import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer


# Columns that will never be model features
DROP_COLS = ["customerID", "Churn_binary"]

# Numeric features that need scaling (TotalCharges also needs imputation for 11 blank rows)
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

# Binary Yes/No columns (will be encoded as 0/1 via OHE drop='if_binary')
BINARY_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService",
    "PaperlessBilling", "MultipleLines", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
]

# Multi-class categoricals
MULTI_CAT_FEATURES = ["InternetService", "Contract", "PaymentMethod"]

# SeniorCitizen is already 0/1 int — pass through as numeric
PASSTHROUGH_FEATURES = ["SeniorCitizen"]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Fix TotalCharges: blank strings -> NaN -> float
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def get_target(df: pd.DataFrame) -> pd.Series:
    return (df["Churn"] == "Yes").astype(int)


def get_features(df: pd.DataFrame) -> pd.DataFrame:
    drop = ["Churn"] + [c for c in DROP_COLS if c in df.columns]
    return df.drop(columns=drop)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore")),
    ])

    multi_cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("bin", binary_pipe, BINARY_FEATURES),
            ("cat", multi_cat_pipe, MULTI_CAT_FEATURES),
            ("pass", "passthrough", PASSTHROUGH_FEATURES),
        ],
        remainder="drop",
    )
