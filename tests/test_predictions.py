"""
Unit Tests for Predictions & Inference
"""

import os
import sys
import pytest
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.prediction import (
    predict_single_student,
    compare_all_models_for_student,
    predict_batch_students
)

@pytest.fixture
def sample_student():
    return {
        "age": 20,
        "gender": "Female",
        "parental_education": "Bachelor's",
        "internet_access": "Yes",
        "extracurricular_participation": "Moderate",
        "study_hours_per_day": 4.5,
        "attendance_percentage": 85.0,
        "sleep_hours": 7.0,
        "previous_exam_score": 75.0,
        "assignment_score": 80.0,
        "internal_marks": 22.0
    }

def test_single_student_prediction(sample_student):
    res = predict_single_student(sample_student, model_name="Random Forest")
    assert "predicted_category" in res
    assert res["predicted_category"] in ["Distinction", "Good", "Pass", "Fail"]
    assert 0.0 <= res["confidence"] <= 100.0
    assert len(res["recommendations"]) > 0

def test_compare_all_models(sample_student):
    res_dict = compare_all_models_for_student(sample_student)
    assert "Random Forest" in res_dict
    assert "K-Nearest Neighbors" in res_dict
    assert "Decision Tree" in res_dict
    assert "Gaussian Naive Bayes" in res_dict

def test_batch_prediction(sample_student):
    df_batch = pd.DataFrame([sample_student, sample_student])
    res_df = predict_batch_students(df_batch, model_name="Random Forest")
    assert "predicted_performance" in res_df.columns
    assert "support_needed" in res_df.columns
    assert len(res_df) == 2

