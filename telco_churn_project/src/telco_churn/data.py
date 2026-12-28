from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import json

import pandas as pd

TARGET = "Churn"
ID_COLUMN = "customerID"
NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_ALLOWED = {
    "gender": {"Female", "Male"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    },
    TARGET: {"Yes", "No"},
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_telco_data(path: str | Path) -> pd.DataFrame:
    """Load source data and distinguish blank TotalCharges from invalid text."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")

    # Keep TotalCharges as text until blank and malformed values are distinguished.
    df = pd.read_csv(path, dtype={"TotalCharges": "string"}, keep_default_na=True)
    if "TotalCharges" not in df.columns:
        raise ValueError("TotalCharges column is missing from the source file.")

    raw_total = df["TotalCharges"].astype("string").str.strip()
    blank_total = raw_total.isna() | raw_total.eq("")
    numeric_total = pd.to_numeric(raw_total.mask(blank_total), errors="coerce")
    malformed = (~blank_total) & numeric_total.isna()
    if malformed.any():
        examples = raw_total[malformed].head(5).tolist()
        raise ValueError(f"TotalCharges contains non-blank, non-numeric values: {examples}")
    df["TotalCharges"] = numeric_total
    return df


def validate_telco_data(df: pd.DataFrame, *, require_clean: bool = True) -> dict[str, Any]:
    required = {
        ID_COLUMN, TARGET, "gender", "SeniorCitizen", "Partner", "Dependents",
        "tenure", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges"
    }
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df[ID_COLUMN].isna().any() or not df[ID_COLUMN].is_unique:
        raise ValueError("customerID must be non-null and unique.")
    if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({"Yes", "No"}):
        raise ValueError("Churn must be non-null and contain only Yes/No.")

    raw_total = df["TotalCharges"].astype("string").str.strip()
    blank_total = raw_total.isna() | raw_total.eq("")
    parsed_total = pd.to_numeric(raw_total.mask(blank_total), errors="coerce")
    malformed_total = (~blank_total) & parsed_total.isna()
    if malformed_total.any():
        examples = raw_total[malformed_total].head(5).tolist()
        raise ValueError(f"TotalCharges contains non-blank, non-numeric values: {examples}")

    for col in NUMERIC_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce")
        if col == "TotalCharges" and not require_clean:
            invalid_missing = values.isna() & pd.to_numeric(df["tenure"], errors="coerce").ne(0)
            if invalid_missing.any():
                raise ValueError("TotalCharges is missing for at least one customer with tenure > 0.")
        elif values.isna().any():
            raise ValueError(f"Numeric column {col} contains missing or non-numeric values.")
        non_missing = values.dropna()
        if (non_missing < 0).any():
            raise ValueError(f"Numeric column {col} contains negative values.")

    senior = pd.to_numeric(df["SeniorCitizen"], errors="coerce")
    tenure = pd.to_numeric(df["tenure"], errors="coerce")
    if not set(senior.dropna().unique()).issubset({0, 1}):
        raise ValueError("SeniorCitizen must be binary (0/1).")
    if not tenure.between(0, 72).all():
        raise ValueError("tenure must be between 0 and 72 months for this dataset.")

    invalid_categories = {}
    for col, allowed in CATEGORICAL_ALLOWED.items():
        if col in df.columns:
            bad = sorted(set(df[col].dropna().unique()) - allowed)
            if bad:
                invalid_categories[col] = bad
    if invalid_categories:
        raise ValueError(f"Unexpected categorical values: {invalid_categories}")

    missing_total = pd.to_numeric(df["TotalCharges"], errors="coerce").isna()
    missing_total_nonzero_tenure = int((missing_total & tenure.ne(0)).sum())
    if require_clean and missing_total.any():
        raise ValueError("TotalCharges still has missing values; run clean_telco_data first.")
    if missing_total_nonzero_tenure:
        raise ValueError(
            "TotalCharges is missing for at least one customer with tenure > 0; "
            "the Phase 1 domain rule cannot safely impute these rows."
        )

    phone_inconsistency = int((
        ((df["PhoneService"] == "No") & (df["MultipleLines"] != "No phone service"))
        | ((df["PhoneService"] == "Yes") & (df["MultipleLines"] == "No phone service"))
    ).sum())
    internet_addons = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies"
    ]
    internet_inconsistency = int(sum((
        ((df["InternetService"] == "No") & (df[col] != "No internet service"))
        | ((df["InternetService"] != "No") & (df[col] == "No internet service"))
    ).sum() for col in internet_addons))
    if phone_inconsistency:
        raise ValueError(f"PhoneService/MultipleLines logical inconsistencies: {phone_inconsistency}")
    if internet_inconsistency:
        raise ValueError(f"InternetService/add-on logical inconsistencies: {internet_inconsistency}")

    if require_clean and df.isna().any().any():
        na = df.isna().sum()
        na = na[na > 0].to_dict()
        raise ValueError(f"Cleaned dataset still contains missing values: {na}")

    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df[ID_COLUMN].duplicated().sum()),
        "missing_totalcharges_before_imputation": int(missing_total.sum()),
        "missing_totalcharges_with_nonzero_tenure": missing_total_nonzero_tenure,
        "phone_service_consistency_violations": phone_inconsistency,
        "internet_addon_consistency_violations": internet_inconsistency,
        "churn_rate": float((df[TARGET] == "Yes").mean()),
        "tenure_min": float(tenure.min()),
        "tenure_max": float(tenure.max()),
    }


def clean_telco_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply documented, domain-specific cleaning without dropping customers."""
    df = raw_df.copy()
    if "TotalCharges" not in df.columns:
        raise ValueError("TotalCharges column is missing.")

    raw_total = df["TotalCharges"].astype("string").str.strip()
    blank_total = raw_total.isna() | raw_total.eq("")
    numeric_total = pd.to_numeric(raw_total.mask(blank_total), errors="coerce")
    malformed = (~blank_total) & numeric_total.isna()
    if malformed.any():
        examples = raw_total[malformed].head(5).tolist()
        raise ValueError(f"TotalCharges contains non-blank, non-numeric values: {examples}")
    df["TotalCharges"] = numeric_total

    missing = df["TotalCharges"].isna()
    tenure = pd.to_numeric(df["tenure"], errors="coerce")
    nonzero_tenure_missing = missing & tenure.ne(0)
    if nonzero_tenure_missing.any():
        raise ValueError(
            "Cannot impute TotalCharges for customers with tenure > 0. "
            "Investigate the source records instead."
        )
    df.loc[missing, "TotalCharges"] = 0.0

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()

    audit = validate_telco_data(df, require_clean=True)
    audit["imputed_totalcharges_rows"] = int(missing.sum())
    audit["missing_totalcharges_before_imputation"] = int(missing.sum())
    audit["missing_totalcharges_after_imputation"] = int(df["TotalCharges"].isna().sum())
    return df, audit


def save_audit_report(audit: dict[str, Any], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
