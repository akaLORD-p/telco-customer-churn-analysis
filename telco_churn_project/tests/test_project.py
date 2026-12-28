from __future__ import annotations

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from telco_churn.data import clean_telco_data, load_raw_telco_data, validate_telco_data
from telco_churn.features import RAW_FEATURES, engineer_features
from telco_churn_pipeline import TelcoChurnPredictor

RAW_PATH = ROOT / "Data" / "Raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def test_raw_data_cleaning_and_audit():
    raw = load_raw_telco_data(RAW_PATH)
    cleaned, audit = clean_telco_data(raw)
    assert cleaned.shape == (7043, 21)
    assert cleaned.isna().sum().sum() == 0
    assert cleaned["customerID"].is_unique
    assert audit["imputed_totalcharges_rows"] == 11
    assert audit["missing_totalcharges_with_nonzero_tenure"] == 0
    assert validate_telco_data(cleaned, require_clean=True)["rows"] == 7043


def test_nonblank_invalid_totalcharges_is_not_silently_imputed():
    raw = load_raw_telco_data(RAW_PATH).head(3).copy()
    raw["TotalCharges"] = raw["TotalCharges"].astype(object)
    raw.loc[raw.index[0], "TotalCharges"] = "not-a-number"
    with pytest.raises(ValueError, match="non-blank, non-numeric"):
        clean_telco_data(raw)


def test_validator_rejects_malformed_nonblank_totalcharges_even_before_cleaning():
    raw = load_raw_telco_data(RAW_PATH).head(3).copy()
    raw["TotalCharges"] = raw["TotalCharges"].astype(object)
    raw.loc[raw.index[0], "TotalCharges"] = "not-a-number"
    with pytest.raises(ValueError, match="non-blank, non-numeric"):
        validate_telco_data(raw, require_clean=False)


def test_feature_engineering_is_rowwise_and_preserves_structural_missingness():
    raw = load_raw_telco_data(RAW_PATH)
    cleaned, _ = clean_telco_data(raw)
    features = engineer_features(cleaned[RAW_FEATURES])
    assert features["ActiveServiceCount"].between(0, 9).all()
    zero_tenure = features["tenure"].eq(0)
    assert zero_tenure.sum() == 11
    assert features.loc[zero_tenure, "AvgMonthlyCharges"].isna().all()
    assert features.loc[zero_tenure, "ChargeDiscrepancy"].isna().all()
    assert features["HasTechProtection"].isin([0, 1]).all()


def test_final_predictor_end_to_end_and_probability_contract():
    artifact = ROOT / "models" / "final_churn_predictor.joblib"
    predictor = joblib.load(artifact)
    raw_test = pd.read_csv(ROOT / "Data" / "Processed" / "X_test_raw.csv")
    probabilities = predictor.predict_proba(raw_test.head(25))
    assert probabilities.shape == (25, 2)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    predictions = predictor.predict_frame(raw_test.head(25))
    assert len(predictions) == 25
    assert set(predictions["risk_flag"].unique()).issubset({0, 1})


def test_final_predictor_handles_zero_tenure_blank_totalcharges():
    predictor = joblib.load(ROOT / "models" / "final_churn_predictor.joblib")
    raw = pd.read_csv(ROOT / "Data" / "Raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    row = raw.loc[raw["tenure"].eq(0), RAW_FEATURES].head(1).copy()
    row["TotalCharges"] = np.nan
    with_blank = predictor.predict_proba(row)
    row["TotalCharges"] = 0.0
    with_zero = predictor.predict_proba(row)
    assert np.allclose(with_blank, with_zero)


def test_final_predictor_rejects_unknown_category():
    predictor = joblib.load(ROOT / "models" / "final_churn_predictor.joblib")
    raw_test = pd.read_csv(ROOT / "Data" / "Processed" / "X_test_raw.csv").head(1).copy()
    raw_test.loc[raw_test.index[0], "Contract"] = "Lifetime"
    with pytest.raises(ValueError, match="Unrecognized categorical values"):
        predictor.predict_proba(raw_test)
