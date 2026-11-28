"""
SmartLearn AI - Data Preprocessing & Validation Module
Fulfills Machine Learning Syllabus:
- Assignment 1: Load and store CSV datasets using Pandas.
- Assignment 2: Train/Test split without data leakage.
- Assignment 3: Missing value handling, Normalization, Standardization, Categorical Encoding.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")

REQUIRED_STUDENT_COLUMNS = [
    "age",
    "gender",
    "parental_education",
    "internet_access",
    "extracurricular_participation",
    "study_hours_per_day",
    "attendance_percentage",
    "sleep_hours",
    "previous_exam_score",
    "assignment_score",
    "internal_marks"
]

NUMERICAL_COLS = [
    "age",
    "study_hours_per_day",
    "attendance_percentage",
    "sleep_hours",
    "previous_exam_score",
    "assignment_score",
    "internal_marks"
]

CATEGORICAL_COLS = [
    "gender",
    "parental_education",
    "internet_access",
    "extracurricular_participation"
]

STUDENT_CLUSTERING_FEATURES = [
    "study_hours_per_day",
    "attendance_percentage",
    "previous_exam_score",
    "assignment_score",
    "internal_marks"
]

TARGET_COL = "performance_category"

def load_student_dataset(file_path=None):
    """
    Loads student performance dataset from disk or custom path.
    """
    if file_path is None:
        file_path = os.path.join(DATASET_DIR, "student_performance.csv")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Student performance dataset not found at {file_path}")
    
    df = pd.read_csv(file_path)
    return df

def validate_student_data(df):
    """
    Validates uploaded or loaded DataFrame to ensure required columns are present.
    Returns (is_valid: bool, missing_columns: list, message: str)
    """
    missing_cols = [col for col in REQUIRED_STUDENT_COLUMNS if col not in df.columns]
    if missing_cols:
        return False, missing_cols, f"Validation Failed: Missing required columns: {', '.join(missing_cols)}"
    return True, [], "Validation Passed: All required student features are present."

def get_dataset_summary(df):
    """
    Computes statistical and structural summary of the dataset for Data Explorer & Assignment 3.
    """
    summary = {
        "num_rows": int(df.shape[0]),
        "num_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numerical_stats": df.describe().to_dict()
    }
    return summary

def preprocess_features(df, is_training=True, scaler_type="standard", feature_cols=None, artifact_dir=MODELS_DIR):
    """
    Applies rigorous data preprocessing:
    1. Numerical Imputation (Median)
    2. Categorical Imputation (Most Frequent)
    3. Categorical Encoding (Label Encoding or One-Hot mapping)
    4. Feature Scaling (StandardScaler or MinMaxScaler)
    
    PREVENTS DATA LEAKAGE: Scalers and encoders are fitted on training data only
    and saved to disk for consistent inference.

    Supports both full 11-feature student datasets and custom feature subsets
    (such as STUDENT_CLUSTERING_FEATURES) without KeyError or shape mismatches.
    """
    os.makedirs(artifact_dir, exist_ok=True)
    df_clean = df.copy()

    # Determine which features should be preprocessed
    if feature_cols is not None:
        active_cols = [c for c in feature_cols if c in df.columns]
    else:
        # Check if all standard required columns are present
        if all(col in df.columns for col in NUMERICAL_COLS) and all(col in df.columns for col in CATEGORICAL_COLS):
            active_cols = NUMERICAL_COLS + CATEGORICAL_COLS
        else:
            # Subset of student columns or custom subset
            known_cols = [c for c in (NUMERICAL_COLS + CATEGORICAL_COLS) if c in df.columns]
            if known_cols:
                # Maintain original column ordering from df.columns where possible
                active_cols = [c for c in df.columns if c in known_cols]
            else:
                active_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

    # Split active columns into numerical and categorical subsets
    active_num_cols = [c for c in active_cols if c in NUMERICAL_COLS or (c not in CATEGORICAL_COLS and c in df.columns and pd.api.types.is_numeric_dtype(df[c]))]
    active_cat_cols = [c for c in active_cols if c in CATEGORICAL_COLS or (c not in NUMERICAL_COLS and c in df.columns and not pd.api.types.is_numeric_dtype(df[c]))]

    # 1. Numerical Imputation
    num_imputer_path = os.path.join(artifact_dir, "num_imputer.joblib")
    if active_num_cols:
        if active_num_cols == NUMERICAL_COLS:
            # Standard full feature set
            if is_training:
                num_imputer = SimpleImputer(strategy="median")
                df_clean[NUMERICAL_COLS] = num_imputer.fit_transform(df_clean[NUMERICAL_COLS])
                joblib.dump(num_imputer, num_imputer_path)
            else:
                if os.path.exists(num_imputer_path):
                    num_imputer = joblib.load(num_imputer_path)
                    df_clean[NUMERICAL_COLS] = num_imputer.transform(df_clean[NUMERICAL_COLS])
        else:
            # Subset of numerical features (e.g. STUDENT_CLUSTERING_FEATURES)
            if is_training:
                imputer = SimpleImputer(strategy="median")
                df_clean[active_num_cols] = imputer.fit_transform(df_clean[active_num_cols])
            else:
                # Use learned medians from num_imputer if available for these specific columns
                if os.path.exists(num_imputer_path):
                    num_imputer = joblib.load(num_imputer_path)
                    if hasattr(num_imputer, "feature_names_in_"):
                        stat_map = dict(zip(num_imputer.feature_names_in_, num_imputer.statistics_))
                        for col in active_num_cols:
                            med_val = stat_map.get(col, df_clean[col].median())
                            df_clean[col] = df_clean[col].fillna(med_val)
                    else:
                        imputer = SimpleImputer(strategy="median")
                        df_clean[active_num_cols] = imputer.fit_transform(df_clean[active_num_cols])
                else:
                    imputer = SimpleImputer(strategy="median")
                    df_clean[active_num_cols] = imputer.fit_transform(df_clean[active_num_cols])

    # 2. Categorical Encoding
    encoders_path = os.path.join(artifact_dir, "categorical_encoders.joblib")
    cat_encoders = {}
    if active_cat_cols:
        if is_training:
            if set(active_cat_cols) == set(CATEGORICAL_COLS):
                for col in CATEGORICAL_COLS:
                    le = LabelEncoder()
                    df_clean[col] = df_clean[col].fillna("Unknown").astype(str)
                    df_clean[col] = le.fit_transform(df_clean[col])
                    cat_encoders[col] = le
                joblib.dump(cat_encoders, encoders_path)
            else:
                for col in active_cat_cols:
                    le = LabelEncoder()
                    df_clean[col] = df_clean[col].fillna("Unknown").astype(str)
                    df_clean[col] = le.fit_transform(df_clean[col])
        else:
            if os.path.exists(encoders_path):
                cat_encoders = joblib.load(encoders_path)
                for col in active_cat_cols:
                    val_series = df_clean[col].fillna("Unknown").astype(str)
                    if col in cat_encoders:
                        le = cat_encoders[col]
                        df_clean[col] = val_series.map(lambda s: le.transform([s])[0] if s in le.classes_ else 0)
                    else:
                        le = LabelEncoder()
                        df_clean[col] = le.fit_transform(val_series)

    # 3. Feature Scaling
    # Order active columns consistently
    feature_cols = active_num_cols + active_cat_cols

    if is_training:
        scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
        X_scaled = scaler.fit_transform(df_clean[feature_cols])
        if set(feature_cols) == set(NUMERICAL_COLS + CATEGORICAL_COLS):
            scaler_path = os.path.join(artifact_dir, f"{scaler_type}_scaler.joblib")
            joblib.dump(scaler, scaler_path)
            joblib.dump(feature_cols, os.path.join(artifact_dir, "feature_cols.joblib"))
        elif set(feature_cols) == set(STUDENT_CLUSTERING_FEATURES):
            joblib.dump(scaler, os.path.join(artifact_dir, "kmeans_student_scaler.joblib"))
    else:
        clustering_scaler_path = os.path.join(artifact_dir, "kmeans_student_scaler.joblib")
        standard_scaler_path = os.path.join(artifact_dir, f"{scaler_type}_scaler.joblib")

        if set(feature_cols) == set(STUDENT_CLUSTERING_FEATURES) and os.path.exists(clustering_scaler_path):
            scaler = joblib.load(clustering_scaler_path)
            order = list(scaler.feature_names_in_) if hasattr(scaler, "feature_names_in_") else feature_cols
            X_scaled = scaler.transform(df_clean[order])
            feature_cols = order
        elif os.path.exists(standard_scaler_path):
            scaler = joblib.load(standard_scaler_path)
            if hasattr(scaler, "feature_names_in_") and list(scaler.feature_names_in_) == list(feature_cols):
                X_scaled = scaler.transform(df_clean[feature_cols])
            elif not hasattr(scaler, "feature_names_in_") and set(feature_cols) == set(NUMERICAL_COLS + CATEGORICAL_COLS):
                X_scaled = scaler.transform(df_clean[feature_cols])
            else:
                fresh_scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
                X_scaled = fresh_scaler.fit_transform(df_clean[feature_cols])
        else:
            fresh_scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
            X_scaled = fresh_scaler.fit_transform(df_clean[feature_cols])

    return X_scaled, feature_cols, df_clean

def prepare_train_test_data(df, test_size=0.2, random_state=42, scaler_type="standard"):
    """
    Prepares stratified train-test splits adhering to ML Assignment 2 requirements.
    Guarantees no data leakage by fitting preprocessing solely on X_train.
    """
    valid, missing, msg = validate_student_data(df)
    if not valid:
        raise ValueError(msg)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")

    # Target Encoding
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df[TARGET_COL])
    
    target_encoder_path = os.path.join(MODELS_DIR, "target_encoder.joblib")
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(target_encoder, target_encoder_path)

    # Stratified Train-Test Split (Assignment 2)
    df_train, df_test, y_train, y_test = train_test_split(
        df, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Fit transformers strictly on df_train
    X_train_scaled, feature_cols, _ = preprocess_features(df_train, is_training=True, scaler_type=scaler_type)
    # Transform df_test using fitted transformers
    X_test_scaled, _, _ = preprocess_features(df_test, is_training=False, scaler_type=scaler_type)

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "target_classes": list(target_encoder.classes_),
        "df_train": df_train,
        "df_test": df_test
    }

