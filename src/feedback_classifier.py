"""
SmartLearn AI - NLP & Text Classification Engine (Multinomial Naive Bayes & TF-IDF)
Fulfills Machine Learning Syllabus:
- Core Platform: Student feedback sentiment analysis.
- Assignment 8: Naive Bayes evaluation (Precision, Recall, F1).
- Assignment 9: Fake News Detection using Text Classification & Naive Bayes.
"""

import os
import sys
import re

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.preprocessing import MODELS_DIR, DATASET_DIR

def clean_text(text):
    """
    Cleans raw text by removing URLs, punctuation, and non-alphabetic characters.
    """
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove web urls
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)
    # Keep letters and basic whitespace
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    # Collapse consecutive spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

def train_text_classifier(df, text_col, label_col, model_name="feedback", max_features=1500, test_size=0.2, random_state=42):
    """
    Trains a complete NLP Text Classification pipeline:
    1. Text cleaning
    2. TF-IDF vectorization with n-grams (1, 2)
    3. Multinomial Naive Bayes with Laplace smoothing (alpha=1.0)
    4. Comprehensive evaluation (Precision, Recall, F1, Confusion Matrix)
    """
    df = df.copy()
    df["cleaned_text"] = df[text_col].apply(clean_text)

    X_texts = np.array(df["cleaned_text"].tolist(), dtype=str)
    y_labels = np.array(df[label_col].tolist(), dtype=str)

    classes = sorted(list(set(y_labels)))

    # Stratified Train/Test split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_texts, y_labels, test_size=test_size, random_state=random_state, stratify=y_labels
    )

    # TF-IDF Vectorizer fit strictly on X_train to prevent leakage
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        sublinear_tf=True,
        stop_words="english"
    )
    X_train_vec = vectorizer.fit_transform(X_train_raw)
    X_test_vec = vectorizer.transform(X_test_raw)

    # Train Multinomial Naive Bayes
    nb = MultinomialNB(alpha=1.0)
    nb.fit(X_train_vec, y_train)

    # Evaluation
    y_pred = nb.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    clf_report_dict = classification_report(y_test, y_pred, target_names=classes, output_dict=True, zero_division=0)
    clf_report_str = classification_report(y_test, y_pred, target_names=classes, zero_division=0)

    # Save artifacts
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(nb, os.path.join(MODELS_DIR, f"{model_name}_nb_model.joblib"))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, f"{model_name}_vectorizer.joblib"))

    return {
        "model": nb,
        "vectorizer": vectorizer,
        "classes": classes,
        "accuracy": float(acc),
        "precision_weighted": float(prec),
        "recall_weighted": float(rec),
        "f1_weighted": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report_dict": clf_report_dict,
        "classification_report_str": clf_report_str,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "sample_size": len(df)
    }

def predict_text(text, model_name="feedback"):
    """
    Inference helper for custom user text inputs.
    Returns predicted label and class confidence probabilities.
    """
    model_path = os.path.join(MODELS_DIR, f"{model_name}_nb_model.joblib")
    vec_path = os.path.join(MODELS_DIR, f"{model_name}_vectorizer.joblib")

    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        raise FileNotFoundError(f"Model or Vectorizer for {model_name} not found. Please train first.")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)

    clean_inp = clean_text(text)
    vec_inp = vectorizer.transform([clean_inp])
    
    pred_class = model.predict(vec_inp)[0]
    probs = model.predict_proba(vec_inp)[0]
    classes = list(model.classes_)

    confidence_dict = {cls: round(float(prob) * 100, 2) for cls, prob in zip(classes, probs)}
    return {
        "predicted_class": pred_class,
        "confidence": round(float(np.max(probs)) * 100, 2),
        "class_probabilities": confidence_dict,
        "cleaned_text": clean_inp
    }

def train_all_text_models():
    """
    Trains both Student Feedback and Fake News text models.
    """
    print("Training Student Feedback Sentiment Classifier...")
    feedback_df = pd.read_csv(os.path.join(DATASET_DIR, "student_feedback.csv"))
    res_feedback = train_text_classifier(
        feedback_df, text_col="feedback_text", label_col="sentiment", model_name="feedback"
    )
    print(f"Feedback Sentiment Model Trained: Accuracy = {res_feedback['accuracy']:.4f}, F1 = {res_feedback['f1_weighted']:.4f}")

    print("\nTraining Fake News Detection Model (Assignment 9)...")
    fake_news_df = pd.read_csv(os.path.join(DATASET_DIR, "fake_news_sample.csv"))
    res_fake_news = train_text_classifier(
        fake_news_df, text_col="text", label_col="label", model_name="fake_news"
    )
    print(f"Fake News Detection Model Trained: Accuracy = {res_fake_news['accuracy']:.4f}, F1 = {res_fake_news['f1_weighted']:.4f}")

    return {
        "feedback": res_feedback,
        "fake_news": res_fake_news
    }

if __name__ == "__main__":
    train_all_text_models()
