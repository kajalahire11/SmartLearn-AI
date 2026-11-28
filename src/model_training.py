"""
SmartLearn AI - Model Training & Evaluation Engine
Fulfills Machine Learning Syllabus:
- Assignment 2: ML workflow and comprehensive model evaluation.
- Assignment 5: KNN classification with K from 1 to 20 and accuracy vs K curve.
- Assignment 6: Decision Tree vs Random Forest ensemble comparison and feature importance.
- Assignment 8: Naive Bayes classification with precision, recall, and F1-score.
"""

import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.preprocessing import prepare_train_test_data, load_student_dataset, MODELS_DIR

def evaluate_classifier(model, X_train, y_train, X_test, y_test, class_names, fit_model=True):
    """
    Fits and rigorously evaluates a classification model.
    Measures training time, test accuracy, precision, recall, F1, confusion matrix, and report.
    """
    start_time = time.perf_counter()
    if fit_model:
        model.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - start_time) * 1000

    # Predictions
    y_pred = model.predict(X_test)
    y_pred_train = model.predict(X_train)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    rec_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_test, y_pred)
    clf_report_dict = classification_report(y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    clf_report_str = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)

    # Probabilities if supported
    has_proba = hasattr(model, "predict_proba")

    return {
        "model": model,
        "train_accuracy": float(train_acc),
        "test_accuracy": float(test_acc),
        "precision_macro": float(prec_macro),
        "precision_weighted": float(prec_weighted),
        "recall_macro": float(rec_macro),
        "recall_weighted": float(rec_weighted),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm.tolist(),
        "classification_report_dict": clf_report_dict,
        "classification_report_str": clf_report_str,
        "training_time_ms": float(train_time_ms),
        "has_predict_proba": has_proba,
        "y_pred": y_pred.tolist(),
        "y_test": y_test.tolist()
    }

def train_knn_with_k_experiment(X_train, y_train, X_test, y_test, class_names, max_k=20):
    """
    Syllabus Assignment 5:
    Trains KNN classification models for K = 1 to 20.
    Uses 5-Fold Stratified Cross-Validation strictly on X_train to pick the best K without test data leakage.
    Evaluates test set performance for all K values to generate the empirical curve.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    k_range = list(range(1, max_k + 1))
    cv_scores = []
    test_scores = []
    train_scores = []

    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="minkowski", p=2)
        # Cross-validation on training set ONLY
        scores = cross_val_score(knn, X_train, y_train, cv=cv, scoring="accuracy")
        cv_scores.append(float(scores.mean()))
        
        # Fit on whole train and check train & test accuracy
        knn.fit(X_train, y_train)
        train_scores.append(float(accuracy_score(y_train, knn.predict(X_train))))
        test_scores.append(float(accuracy_score(y_test, knn.predict(X_test))))

    # Best K determined by CV score on training set
    best_k_idx = int(np.argmax(cv_scores))
    best_k = k_range[best_k_idx]

    # Train final best KNN model
    best_knn = KNeighborsClassifier(n_neighbors=best_k, weights="distance", metric="minkowski", p=2)
    eval_result = evaluate_classifier(best_knn, X_train, y_train, X_test, y_test, class_names)
    eval_result["best_k"] = best_k
    eval_result["k_experiment"] = {
        "k_values": k_range,
        "cv_accuracy": cv_scores,
        "train_accuracy": train_scores,
        "test_accuracy": test_scores,
        "best_k": best_k,
        "best_cv_score": cv_scores[best_k_idx]
    }

    # Save model
    joblib.dump(best_knn, os.path.join(MODELS_DIR, "knn_model.joblib"))
    joblib.dump(eval_result["k_experiment"], os.path.join(MODELS_DIR, "knn_k_experiment.joblib"))
    return eval_result

def train_decision_tree(X_train, y_train, X_test, y_test, class_names, feature_names, max_depth=6, criterion="gini"):
    """
    Syllabus Assignment 6:
    Trains Decision Tree Classifier, extracts feature importance and tree metrics.
    """
    dt = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=8,
        min_samples_leaf=4,
        random_state=42
    )
    eval_result = evaluate_classifier(dt, X_train, y_train, X_test, y_test, class_names)
    
    # Feature importances
    importances = dt.feature_importances_
    feat_imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    eval_result["feature_importances"] = feat_imp_df.to_dict(orient="records")
    eval_result["tree_depth"] = int(dt.get_depth())
    eval_result["n_leaves"] = int(dt.get_n_leaves())

    joblib.dump(dt, os.path.join(MODELS_DIR, "dt_model.joblib"))
    return eval_result

def train_random_forest(X_train, y_train, X_test, y_test, class_names, feature_names, n_estimators=100, max_depth=8):
    """
    Syllabus Assignment 6:
    Trains Random Forest Classifier, compares with Decision Tree, computes ensemble importances.
    """
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=6,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    eval_result = evaluate_classifier(rf, X_train, y_train, X_test, y_test, class_names)

    importances = rf.feature_importances_
    feat_imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    eval_result["feature_importances"] = feat_imp_df.to_dict(orient="records")
    eval_result["n_estimators"] = n_estimators

    joblib.dump(rf, os.path.join(MODELS_DIR, "rf_model.joblib"))
    return eval_result

def train_gaussian_nb(X_train, y_train, X_test, y_test, class_names):
    """
    Syllabus Assignment 8:
    Trains Gaussian Naive Bayes Classifier for continuous student performance features.
    Evaluates precision, recall, F1-score, and confusion matrix.
    """
    gnb = GaussianNB(var_smoothing=1e-8)
    eval_result = evaluate_classifier(gnb, X_train, y_train, X_test, y_test, class_names)
    eval_result["class_priors"] = gnb.class_prior_.tolist()

    joblib.dump(gnb, os.path.join(MODELS_DIR, "gnb_model.joblib"))
    return eval_result

def train_all_models(df=None, test_size=0.2, random_state=42):
    """
    Executes the complete training pipeline across all 4 algorithms.
    Returns comparison metrics and saves all artifacts.
    """
    if df is None:
        df = load_student_dataset()

    data = prepare_train_test_data(df, test_size=test_size, random_state=random_state)
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    class_names = data["target_classes"]
    feature_names = data["feature_cols"]

    print("Training K-Nearest Neighbors with K=1..20...")
    knn_results = train_knn_with_k_experiment(X_train, y_train, X_test, y_test, class_names)

    print("Training Decision Tree...")
    dt_results = train_decision_tree(X_train, y_train, X_test, y_test, class_names, feature_names)

    print("Training Random Forest Ensemble...")
    rf_results = train_random_forest(X_train, y_train, X_test, y_test, class_names, feature_names)

    print("Training Gaussian Naive Bayes...")
    gnb_results = train_gaussian_nb(X_train, y_train, X_test, y_test, class_names)

    # Comparison summary table
    comparison_records = [
        {
            "Algorithm": "K-Nearest Neighbors",
            "Best Config": f"K={knn_results['best_k']}",
            "Train Accuracy": knn_results["train_accuracy"],
            "Test Accuracy": knn_results["test_accuracy"],
            "Precision (Macro)": knn_results["precision_macro"],
            "Recall (Macro)": knn_results["recall_macro"],
            "F1-Score (Macro)": knn_results["f1_macro"],
            "Training Time (ms)": knn_results["training_time_ms"]
        },
        {
            "Algorithm": "Decision Tree",
            "Best Config": f"Max Depth={dt_results['tree_depth']}",
            "Train Accuracy": dt_results["train_accuracy"],
            "Test Accuracy": dt_results["test_accuracy"],
            "Precision (Macro)": dt_results["precision_macro"],
            "Recall (Macro)": dt_results["recall_macro"],
            "F1-Score (Macro)": dt_results["f1_macro"],
            "Training Time (ms)": dt_results["training_time_ms"]
        },
        {
            "Algorithm": "Random Forest",
            "Best Config": f"{rf_results['n_estimators']} Trees",
            "Train Accuracy": rf_results["train_accuracy"],
            "Test Accuracy": rf_results["test_accuracy"],
            "Precision (Macro)": rf_results["precision_macro"],
            "Recall (Macro)": rf_results["recall_macro"],
            "F1-Score (Macro)": rf_results["f1_macro"],
            "Training Time (ms)": rf_results["training_time_ms"]
        },
        {
            "Algorithm": "Gaussian Naive Bayes",
            "Best Config": "var_smoothing=1e-8",
            "Train Accuracy": gnb_results["train_accuracy"],
            "Test Accuracy": gnb_results["test_accuracy"],
            "Precision (Macro)": gnb_results["precision_macro"],
            "Recall (Macro)": gnb_results["recall_macro"],
            "F1-Score (Macro)": gnb_results["f1_macro"],
            "Training Time (ms)": gnb_results["training_time_ms"]
        }
    ]

    comparison_df = pd.DataFrame(comparison_records)
    joblib.dump(comparison_df, os.path.join(MODELS_DIR, "models_comparison.joblib"))
    
    full_results = {
        "knn": knn_results,
        "dt": dt_results,
        "rf": rf_results,
        "gnb": gnb_results,
        "comparison_table": comparison_df.to_dict(orient="records"),
        "class_names": class_names,
        "feature_names": feature_names
    }
    joblib.dump(full_results, os.path.join(MODELS_DIR, "full_evaluation_results.joblib"))

    print("\nModel Training Complete! Summary Benchmark:")
    print(comparison_df.to_string(index=False))
    return full_results

if __name__ == "__main__":
    train_all_models()
