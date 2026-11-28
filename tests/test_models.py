"""
Unit Tests for Machine Learning Models & Evaluation
"""

import os
import sys
import pytest
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import prepare_train_test_data, load_student_dataset
from src.model_training import (
    train_knn_with_k_experiment,
    train_decision_tree,
    train_random_forest,
    train_gaussian_nb
)

@pytest.fixture(scope="module")
def dataset_splits():
    df = load_student_dataset()
    return prepare_train_test_data(df, test_size=0.2, random_state=42)

def test_knn_training_and_k_curve(dataset_splits):
    data = dataset_splits
    res = train_knn_with_k_experiment(
        data["X_train"], data["y_train"], data["X_test"], data["y_test"],
        data["target_classes"], max_k=10
    )
    assert "best_k" in res
    assert 1 <= res["best_k"] <= 10
    assert 0.0 < res["test_accuracy"] <= 1.0
    assert len(res["k_experiment"]["cv_accuracy"]) == 10

def test_decision_tree_feature_importances(dataset_splits):
    data = dataset_splits
    res = train_decision_tree(
        data["X_train"], data["y_train"], data["X_test"], data["y_test"],
        data["target_classes"], data["feature_cols"]
    )
    assert 0.0 < res["test_accuracy"] <= 1.0
    assert len(res["feature_importances"]) == len(data["feature_cols"])
    assert res["tree_depth"] > 0

def test_random_forest_training(dataset_splits):
    data = dataset_splits
    res = train_random_forest(
        data["X_train"], data["y_train"], data["X_test"], data["y_test"],
        data["target_classes"], data["feature_cols"], n_estimators=20
    )
    assert 0.0 < res["test_accuracy"] <= 1.0
    assert res["n_estimators"] == 20

def test_gaussian_nb_training(dataset_splits):
    data = dataset_splits
    res = train_gaussian_nb(
        data["X_train"], data["y_train"], data["X_test"], data["y_test"],
        data["target_classes"]
    )
    assert 0.0 < res["test_accuracy"] <= 1.0
    assert "class_priors" in res

