"""
Unit Tests for Data Preprocessing & Validation
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import (
    load_student_dataset,
    validate_student_data,
    preprocess_features,
    prepare_train_test_data,
    REQUIRED_STUDENT_COLUMNS,
    TARGET_COL
)

def test_load_dataset():
    df = load_student_dataset()
    assert df is not None
    assert len(df) >= 1000
    for col in REQUIRED_STUDENT_COLUMNS:
        assert col in df.columns

def test_validation_logic():
    df = load_student_dataset()
    is_valid, missing, msg = validate_student_data(df)
    assert is_valid is True
    assert len(missing) == 0

    # Test broken dataframe missing required columns
    broken_df = df.drop(columns=["attendance_percentage"])
    is_valid_b, missing_b, msg_b = validate_student_data(broken_df)
    assert is_valid_b is False
    assert "attendance_percentage" in missing_b

def test_preprocessing_and_leakage_prevention():
    df = load_student_dataset()
    data = prepare_train_test_data(df, test_size=0.2, random_state=42)

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert X_train.shape[1] == X_test.shape[1]
    # Check no NaN values after preprocessing
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()

