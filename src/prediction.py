"""
SmartLearn AI - Prediction & Inference Engine
Handles single-student real-time prediction, multi-model comparison,
confidence intervals, feature contribution attribution, and batch CSV predictions.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import (
    MODELS_DIR,
    NUMERICAL_COLS,
    CATEGORICAL_COLS,
    validate_student_data,
    preprocess_features
)

MODEL_FILENAME_MAP = {
    "Random Forest": "rf_model.joblib",
    "K-Nearest Neighbors": "knn_model.joblib",
    "Decision Tree": "dt_model.joblib",
    "Gaussian Naive Bayes": "gnb_model.joblib"
}

def load_trained_model(model_name="Random Forest"):
    """
    Loads serialized model by human-readable name.
    """
    fname = MODEL_FILENAME_MAP.get(model_name, "rf_model.joblib")
    path = os.path.join(MODELS_DIR, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file '{fname}' not found. Please train models first.")
    return joblib.load(path)

def load_target_encoder():
    """
    Loads target label encoder.
    """
    path = os.path.join(MODELS_DIR, "target_encoder.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError("Target encoder not found.")
    return joblib.load(path)

def predict_single_student(student_data, model_name="Random Forest"):
    """
    Performs inference for an individual student record.
    student_data is a dictionary with student features.
    
    Returns:
    - predicted_category (str)
    - confidence (float)
    - class_probabilities (dict)
    - feature_contributions (list of dicts)
    - support_needed (str: 'Yes' / 'No')
    - support_reasons (list of str)
    - recommendations (list of str)
    """
    # Create single-row DataFrame
    df_single = pd.DataFrame([student_data])
    
    # Preprocess
    X_scaled, feature_cols, _ = preprocess_features(df_single, is_training=False, scaler_type="standard")

    model = load_trained_model(model_name)
    target_enc = load_target_encoder()

    pred_idx = model.predict(X_scaled)[0]
    predicted_category = target_enc.inverse_transform([pred_idx])[0]

    # Probabilities
    has_proba = hasattr(model, "predict_proba")
    class_probs = {}
    confidence = 0.0
    if has_proba:
        probs = model.predict_proba(X_scaled)[0]
        for cls_name, prob in zip(target_enc.classes_, probs):
            class_probs[cls_name] = round(float(prob) * 100, 2)
        confidence = round(float(np.max(probs)) * 100, 2)

    # Feature contribution heuristic
    feature_contributions = []
    # Benchmark student feature with standard references
    norm_vals = X_scaled[0]
    for feat_name, z_score in zip(feature_cols, norm_vals):
        val = student_data.get(feat_name, None)
        impact = "Positive" if z_score >= 0.2 else ("Negative" if z_score <= -0.2 else "Neutral")
        feature_contributions.append({
            "feature": feat_name,
            "raw_value": val,
            "z_score": round(float(z_score), 2),
            "impact": impact
        })
    # Sort negative impacts first for actionable diagnosis
    feature_contributions.sort(key=lambda x: x["z_score"])

    # Support Needed Evaluation
    support_needed = "No"
    support_reasons = []
    recommendations = []

    att = float(student_data.get("attendance_percentage", 100))
    study_hrs = float(student_data.get("study_hours_per_day", 4))
    prev_score = float(student_data.get("previous_exam_score", 70))
    internal = float(student_data.get("internal_marks", 20))
    sleep = float(student_data.get("sleep_hours", 7))

    if predicted_category in ["Fail", "Pass"] or att < 65.0 or prev_score < 50.0:
        support_needed = "Yes"

    if att < 75.0:
        support_reasons.append(f"Low Attendance ({att}%): High risk of missing fundamental conceptual lectures.")
        recommendations.append("Prioritize attending mandatory lecture & lab hours to bring attendance above 75%.")

    if study_hrs < 3.0:
        support_reasons.append(f"Low Study Time ({study_hrs} hrs/day): Insufficient independent practice.")
        recommendations.append("Adopt 90-minute focused daily study blocks with active recall methods.")

    if prev_score < 50.0:
        support_reasons.append(f"Sub-par Previous Exam Score ({prev_score}): Incomplete foundational mastery.")
        recommendations.append("Schedule remedial revision for prerequisite chapters with course TA.")

    if internal < 15.0:
        support_reasons.append(f"Low Internal Marks ({internal}/30): Underperformance in continuous assessments.")
        recommendations.append("Submit weekly problem sets ahead of deadlines to clarify assignment rubrics.")

    if sleep < 6.0:
        support_reasons.append(f"Inadequate Sleep ({sleep} hrs): Cognitive fatigue hampers retention and test focus.")
        recommendations.append("Target a consistent sleep schedule of 7 to 8 hours to enhance neural memory consolidation.")

    if not recommendations:
        recommendations.append("Performance is robust. Continue consistent daily study and explore peer mentorship opportunities.")

    return {
        "model_used": model_name,
        "predicted_category": predicted_category,
        "confidence": confidence,
        "class_probabilities": class_probs,
        "feature_contributions": feature_contributions,
        "support_needed": support_needed,
        "support_reasons": support_reasons,
        "recommendations": recommendations
    }

def compare_all_models_for_student(student_data):
    """
    Runs prediction for single student across all 4 trained models.
    Allows user to directly compare how KNN, DT, RF, and GNB interpret the student!
    """
    results = {}
    for model_name in MODEL_FILENAME_MAP.keys():
        try:
            res = predict_single_student(student_data, model_name=model_name)
            results[model_name] = res
        except Exception as e:
            results[model_name] = {"error": str(e)}
    return results

def predict_batch_students(df, model_name="Random Forest"):
    """
    Performs batch predictions on an uploaded dataset.
    Validates columns, runs model inference, and adds prediction columns.
    """
    is_valid, missing, msg = validate_student_data(df)
    if not is_valid:
        raise ValueError(msg)

    X_scaled, _, _ = preprocess_features(df, is_training=False, scaler_type="standard")
    model = load_trained_model(model_name)
    target_enc = load_target_encoder()

    pred_indices = model.predict(X_scaled)
    predicted_classes = target_enc.inverse_transform(pred_indices)

    df_result = df.copy()
    df_result["predicted_performance"] = predicted_classes

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_scaled)
        confidences = np.max(probs, axis=1) * 100
        df_result["confidence_percentage"] = np.round(confidences, 2)

    # Compute Support Needed flag
    support_flags = []
    for _, row in df.iterrows():
        att = float(row.get("attendance_percentage", 100))
        prev = float(row.get("previous_exam_score", 70))
        cat = row.get("predicted_performance", "Good")
        if cat in ["Fail", "Pass"] or att < 65.0 or prev < 50.0:
            support_flags.append("Yes")
        else:
            support_flags.append("No")

    df_result["support_needed"] = support_flags
    return df_result

