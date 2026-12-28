"""Portable inference wrapper for the final Telco churn model.

Load this class from the project root before unpickling the joblib artifact.
The selected model uses the 19 original predictors; the six engineered
features are retained for analysis but were not selected for inference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]
NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
ALLOWED_CATEGORIES = {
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
        "Bank transfer (automatic)", "Credit card (automatic)",
    },
}
INTERNET_ADDONS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


class TelcoChurnPredictor:
    """Raw customer rows -> calibrated churn probability and provisional risk flag."""

    def __init__(
        self,
        preprocessor,
        classifier,
        calibration_slope: float = 1.0,
        calibration_intercept: float = 0.0,
        raw_threshold: float = 0.5,
    ) -> None:
        if calibration_slope <= 0:
            raise ValueError("Calibration slope must be positive for threshold equivalence.")
        if not 0 < raw_threshold < 1:
            raise ValueError("raw_threshold must be strictly between 0 and 1.")
        self.preprocessor = preprocessor
        self.classifier = classifier
        self.calibration_slope = float(calibration_slope)
        self.calibration_intercept = float(calibration_intercept)
        self.raw_threshold = float(raw_threshold)
        self.threshold = float(self._calibrate(np.array([self.raw_threshold]))[0])
        self.classes_ = np.array([0, 1])

    @staticmethod
    def _logit(probability):
        p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def _calibrate(self, probability):
        z = self.calibration_slope * self._logit(probability) + self.calibration_intercept
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _validate_and_prepare(raw_df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(raw_df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        missing = [c for c in RAW_FEATURE_COLUMNS if c not in raw_df.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")

        features = raw_df[RAW_FEATURE_COLUMNS].copy()
        for col in NUMERIC_COLUMNS:
            features[col] = pd.to_numeric(features[col], errors="coerce")
        for col in ALLOWED_CATEGORIES:
            features[col] = features[col].astype("string").str.strip()

        zero_tenure = features["tenure"].eq(0)
        features.loc[zero_tenure & features["TotalCharges"].isna(), "TotalCharges"] = 0.0

        if features[NUMERIC_COLUMNS].isna().any().any():
            bad = features[NUMERIC_COLUMNS].columns[features[NUMERIC_COLUMNS].isna().any()].tolist()
            raise ValueError(f"Missing or non-numeric values in numeric inputs: {bad}")
        if not np.isfinite(features[NUMERIC_COLUMNS].to_numpy(dtype=float)).all():
            raise ValueError("Numeric inputs must be finite values.")
        if (features[["tenure", "MonthlyCharges", "TotalCharges"]] < 0).any().any():
            raise ValueError("Tenure and charge inputs cannot be negative.")
        if not features["SeniorCitizen"].isin([0, 1]).all():
            raise ValueError("SeniorCitizen must contain only 0 or 1.")
        if not features["tenure"].between(0, 72).all():
            raise ValueError("tenure must be between 0 and 72 months for this dataset.")
        if not np.equal(features["tenure"], np.floor(features["tenure"])).all():
            raise ValueError("tenure must be an integer number of months.")

        invalid = {}
        for col, allowed in ALLOWED_CATEGORIES.items():
            bad = sorted(set(features[col].dropna().unique()) - allowed)
            if bad:
                invalid[col] = bad
        if invalid:
            raise ValueError(f"Unrecognized categorical values: {invalid}")
        if features[list(ALLOWED_CATEGORIES)].isna().any().any():
            raise ValueError("Categorical input fields cannot be missing.")

        phone_inconsistent = (
            (features["PhoneService"].eq("No") & features["MultipleLines"].ne("No phone service"))
            | (features["PhoneService"].eq("Yes") & features["MultipleLines"].eq("No phone service"))
        )
        if phone_inconsistent.any():
            raise ValueError("MultipleLines must be 'No phone service' when PhoneService is 'No'.")

        internet_inconsistent = pd.concat(
            [
                (features["InternetService"].eq("No") & features[col].ne("No internet service"))
                | (features["InternetService"].ne("No") & features[col].eq("No internet service"))
                for col in INTERNET_ADDONS
            ],
            axis=1,
        ).any(axis=1)
        if internet_inconsistent.any():
            raise ValueError("Internet add-on fields must be 'No internet service' when InternetService is 'No'.")

        return features

    def predict_raw_proba(self, raw_df: pd.DataFrame) -> np.ndarray:
        features = self._validate_and_prepare(raw_df)
        transformed = self.preprocessor.transform(features)
        return self.classifier.predict_proba(transformed)[:, 1]

    def predict_proba(self, raw_df: pd.DataFrame) -> np.ndarray:
        calibrated = self._calibrate(self.predict_raw_proba(raw_df))
        return np.column_stack([1.0 - calibrated, calibrated])

    def predict(self, raw_df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(raw_df)[:, 1] >= self.threshold).astype(int)

    def predict_frame(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        probability = self.predict_proba(raw_df)[:, 1]
        result = pd.DataFrame(index=raw_df.index)
        if "customerID" in raw_df.columns:
            result["customerID"] = raw_df["customerID"].values
        result["churn_probability"] = probability
        result["risk_flag"] = (probability >= self.threshold).astype(int)
        result["threshold_used_calibrated"] = self.threshold
        result["raw_threshold_equivalent"] = self.raw_threshold
        return result
