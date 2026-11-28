"""
Unit Tests for NLP Feedback & Fake News Text Classification
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.feedback_classifier import clean_text, predict_text

def test_clean_text():
    raw = "Check out https://test.edu/ml! The PROFESSOR is great &amp; helpful."
    cleaned = clean_text(raw)
    assert "https" not in cleaned
    assert cleaned == "check out the professor is great amp helpful"

def test_feedback_inference():
    text = "The machine learning lab assignments and faculty explanations were outstanding."
    res = predict_text(text, model_name="feedback")
    assert res["predicted_class"] in ["Positive", "Neutral", "Negative"]
    assert 0.0 <= res["confidence"] <= 100.0

def test_fake_news_inference():
    text = "Astronomers at NASA announce peer-reviewed discovery of distant galaxy cluster."
    res = predict_text(text, model_name="fake_news")
    assert res["predicted_class"] in ["Real", "Fake"]
    assert 0.0 <= res["confidence"] <= 100.0

