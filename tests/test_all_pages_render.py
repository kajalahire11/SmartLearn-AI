"""
Automated Integration Tests: Verify All 14 Application Pages Render Successfully
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import load_student_dataset
from app_pages.p01_dashboard import render_dashboard
from app_pages.p02_predictions import render_predictions
from app_pages.p03_data_explorer import render_data_explorer
from app_pages.p04_eda import render_eda
from app_pages.p05_model_lab import render_model_lab
from app_pages.p06_clustering import render_clustering
from app_pages.p07_feedback_nlp import render_feedback_nlp
from app_pages.p08_ai_assistant import render_ai_assistant
from app_pages.p09_reports import render_reports
from app_pages.p10_sales_clustering import render_sales_clustering
from app_pages.p11_fake_news import render_fake_news
from app_pages.p12_transformer_lab import render_transformer_lab
from app_pages.p13_syllabus_mapping import render_syllabus_mapping
from app_pages.p14_viva_prep import render_viva_prep

@pytest.fixture(scope="module")
def student_df():
    return load_student_dataset()

def test_page_01_dashboard(student_df):
    render_dashboard(student_df)

def test_page_02_predictions(student_df):
    render_predictions(student_df)

def test_page_03_data_explorer(student_df):
    render_data_explorer(student_df)

def test_page_04_eda(student_df):
    render_eda(student_df)

def test_page_05_model_lab(student_df):
    render_model_lab(student_df)

def test_page_06_clustering(student_df):
    render_clustering(student_df)

def test_page_07_feedback_nlp():
    render_feedback_nlp()

def test_page_08_ai_assistant(student_df):
    render_ai_assistant(student_df)

def test_page_09_reports(student_df):
    render_reports(student_df)

def test_page_10_sales_clustering():
    render_sales_clustering()

def test_page_11_fake_news():
    render_fake_news()

def test_page_12_transformer_lab():
    render_transformer_lab()

def test_page_13_syllabus_mapping():
    render_syllabus_mapping()

def test_page_14_viva_prep():
    render_viva_prep()
