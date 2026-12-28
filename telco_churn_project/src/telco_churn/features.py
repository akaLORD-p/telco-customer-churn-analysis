from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]

ENGINEERED_FEATURES = [
    "ActiveServiceCount", "IsNewCustomer", "AvgMonthlyCharges",
    "ChargeDiscrepancy", "HasTechProtection", "TenureGroup"
]

ENGINEERED_GROUPS = {
    "service_summary": ["ActiveServiceCount", "HasTechProtection"],
    "lifecycle": ["IsNewCustomer", "TenureGroup"],
    "financial": ["AvgMonthlyCharges", "ChargeDiscrepancy"],
}

RAW_NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
RAW_CATEGORICAL_FEATURES = [c for c in RAW_FEATURES if c not in RAW_NUMERIC_FEATURES]
ENGINEERED_NUMERIC_FEATURES = [
    "ActiveServiceCount", "IsNewCustomer", "AvgMonthlyCharges",
    "ChargeDiscrepancy", "HasTechProtection"
]
ENGINEERED_CATEGORICAL_FEATURES = ["TenureGroup"]
STRUCTURAL_MISSING_FEATURES = ["AvgMonthlyCharges", "ChargeDiscrepancy"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise features; no population-level statistics are learned here."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing raw feature columns: {missing}")

    out = df.copy()
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if out[["tenure", "MonthlyCharges", "TotalCharges"]].isna().any().any():
        raise ValueError("Numeric source fields must be cleaned before feature engineering.")

    # Count base services and paid add-ons as explicit indicators. This avoids
    # treating PhoneService and MultipleLines as the same concept.
    service_indicators = [
        out["PhoneService"].eq("Yes"),
        out["MultipleLines"].eq("Yes"),
        out["InternetService"].ne("No"),
        out["OnlineSecurity"].eq("Yes"),
        out["OnlineBackup"].eq("Yes"),
        out["DeviceProtection"].eq("Yes"),
        out["TechSupport"].eq("Yes"),
        out["StreamingTV"].eq("Yes"),
        out["StreamingMovies"].eq("Yes"),
    ]
    out["ActiveServiceCount"] = np.column_stack(service_indicators).sum(axis=1).astype(int)

    out["IsNewCustomer"] = out["tenure"].eq(0).astype(int)
    tenure_denominator = out["tenure"].replace(0, np.nan)
    out["AvgMonthlyCharges"] = out["TotalCharges"] / tenure_denominator
    out.loc[out["tenure"].eq(0), "AvgMonthlyCharges"] = np.nan

    # This is a cross-sectional difference, NOT evidence of a recent price increase.
    out["ChargeDiscrepancy"] = out["MonthlyCharges"] - out["AvgMonthlyCharges"]
    out["HasTechProtection"] = (
        out["OnlineSecurity"].eq("Yes")
        | out["DeviceProtection"].eq("Yes")
        | out["TechSupport"].eq("Yes")
    ).astype(int)
    out["TenureGroup"] = pd.cut(
        out["tenure"],
        bins=[-1, 12, 24, 48, 60, np.inf],
        labels=["0-12m", "13-24m", "25-48m", "49-60m", "Over 60m"],
        include_lowest=True,
    )
    return out


def get_feature_columns(include_engineered: bool = True) -> list[str]:
    return RAW_FEATURES + (ENGINEERED_FEATURES if include_engineered else [])


def make_preprocessor(feature_columns: list[str], *, scale_numeric: bool = False) -> ColumnTransformer:
    """Build a fold-local preprocessor; fit it only inside each training fold."""
    numeric_cols = [
        c for c in feature_columns
        if c in RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
        and c not in STRUCTURAL_MISSING_FEATURES
    ]
    structural_cols = [c for c in feature_columns if c in STRUCTURAL_MISSING_FEATURES]
    categorical_cols = [
        c for c in feature_columns
        if c in RAW_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
    ]

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    structural_steps = [("imputer", SimpleImputer(strategy="constant", fill_value=0.0))]
    if scale_numeric:
        structural_steps.append(("scaler", StandardScaler()))
    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop=None)),
    ]

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric_cols))
    if structural_cols:
        transformers.append(("structural_missing", Pipeline(structural_steps), structural_cols))
    if categorical_cols:
        transformers.append(("categorical", Pipeline(categorical_steps), categorical_cols))

    if not transformers:
        raise ValueError("No recognized columns supplied to the preprocessor.")
    return ColumnTransformer(
        transformers=transformers, remainder="drop",
        verbose_feature_names_out=False, sparse_threshold=0.0
    )
