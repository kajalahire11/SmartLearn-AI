"""
SmartLearn AI - Intelligent Student Performance Analytics & Prediction System
Main Application Orchestrator & Router

Tagline: Understand Performance. Predict Potential. Improve Learning.
"""

import os
import sys

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd

from src.preprocessing import load_student_dataset, DATASET_DIR
from src.data_generator import generate_student_performance_dataset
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

# Page Configuration
st.set_page_config(
    page_title="SmartLearn AI – Student Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS
css_path = os.path.join(PROJECT_ROOT, "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Ensure Active Dataset is Loaded & Resilient
if "active_dataset" not in st.session_state or st.session_state["active_dataset"] is None:
    try:
        st.session_state["active_dataset"] = load_student_dataset()
    except Exception as e:
        # Fallback: synthesize dataset automatically if missing
        try:
            generate_student_performance_dataset()
            st.session_state["active_dataset"] = load_student_dataset()
        except Exception as err:
            st.error(f"Critical error loading dataset: {str(err)}")
            st.session_state["active_dataset"] = None

df = st.session_state.get("active_dataset")

# Sidebar Branding & Navigation
with st.sidebar:
    st.markdown("""
        <div style="text-align: center; padding: 1rem 0 0.5rem 0;">
            <div style="font-size: 2.2rem;">🎓</div>
            <h2 style="margin: 0; color: #1E293B; font-weight: 800; letter-spacing: -0.5px;">SmartLearn AI</h2>
            <p style="font-size: 0.8rem; color: #2563EB; font-weight: 600; margin-top: 0.2rem;">
                Intelligent Student Analytics & Prediction System
            </p>
        </div>
        <hr style="margin: 0.5rem 0 1rem 0; border: none; border-top: 1px solid #E2E8F0;">
    """, unsafe_allow_html=True)

    nav_mode = st.radio(
        "Navigation Mode:",
        ["Categorized Menu", "All 14 Pages (Direct List)"],
        index=0,
        label_visibility="collapsed"
    )

    if nav_mode == "Categorized Menu":
        nav_category = st.radio(
            "Category:",
            ["📊 Main Application Modules", "🎓 Syllabus Practical Assignments"],
            index=0
        )

        if nav_category == "📊 Main Application Modules":
            page_selection = st.radio(
                "Select Module:",
                [
                    "🏠 Overview Dashboard",
                    "🎯 Student Performance Prediction",
                    "🔍 Data Explorer & Schema",
                    "📈 Exploratory Data Analysis (EDA)",
                    "🔬 ML Model Laboratory",
                    "📍 Student Clustering & Profiling",
                    "💬 Feedback Sentiment Analysis (NLP)",
                    "🤖 AI Study Assistant & Advisor",
                    "📄 Reports & Downloads Center"
                ],
                key="cat_main_radio"
            )
        else:
            page_selection = st.radio(
                "Select Practical Assignment:",
                [
                    "📋 Practical Syllabus Mapping (All 10)",
                    "🛒 Assignment 7: Sales Clustering Lab",
                    "🕵️ Assignment 9: Fake News Detection",
                    "⚡ Assignment 10: Transformer Architecture & LLMs",
                    "🎓 ML Concepts & Viva Preparation"
                ],
                key="cat_syllabus_radio"
            )
    else:
        page_selection = st.selectbox(
            "Go to Page:",
            [
                "🏠 Overview Dashboard",
                "🎯 Student Performance Prediction",
                "🔍 Data Explorer & Schema",
                "📈 Exploratory Data Analysis (EDA)",
                "🔬 ML Model Laboratory",
                "📍 Student Clustering & Profiling",
                "💬 Feedback Sentiment Analysis (NLP)",
                "🤖 AI Study Assistant & Advisor",
                "📄 Reports & Downloads Center",
                "📋 Practical Syllabus Mapping (All 10)",
                "🛒 Assignment 7: Sales Clustering Lab",
                "🕵️ Assignment 9: Fake News Detection",
                "⚡ Assignment 10: Transformer Architecture & LLMs",
                "🎓 ML Concepts & Viva Preparation"
            ],
            key="direct_page_select"
        )

    st.markdown("---")
    if df is not None:
        st.caption(f"📁 Active Dataset: **{len(df):,} Students**")
        if st.button("🔄 Reset to Default Dataset"):
            st.session_state["active_dataset"] = load_student_dataset()
            st.rerun()

    st.markdown("""
        <div style="font-size: 0.72rem; color: #64748B; text-align: center; margin-top: 1rem;">
            SmartLearn AI v1.0.0 · Final Year Capstone Project<br>
            Computer Engineering Dept.
        </div>
    """, unsafe_allow_html=True)

# Centralized Dispatcher Mapping: All 14 Pages Guaranteed
PAGE_DISPATCHER = {
    "🏠 Overview Dashboard": lambda: render_dashboard(df),
    "🎯 Student Performance Prediction": lambda: render_predictions(df),
    "🔍 Data Explorer & Schema": lambda: render_data_explorer(df),
    "📈 Exploratory Data Analysis (EDA)": lambda: render_eda(df),
    "🔬 ML Model Laboratory": lambda: render_model_lab(df),
    "📍 Student Clustering & Profiling": lambda: render_clustering(df),
    "💬 Feedback Sentiment Analysis (NLP)": lambda: render_feedback_nlp(),
    "🤖 AI Study Assistant & Advisor": lambda: render_ai_assistant(df),
    "📄 Reports & Downloads Center": lambda: render_reports(df),
    "📋 Practical Syllabus Mapping (All 10)": lambda: render_syllabus_mapping(),
    "🛒 Assignment 7: Sales Clustering Lab": lambda: render_sales_clustering(),
    "🕵️ Assignment 9: Fake News Detection": lambda: render_fake_news(),
    "⚡ Assignment 10: Transformer Architecture & LLMs": lambda: render_transformer_lab(),
    "🎓 ML Concepts & Viva Preparation": lambda: render_viva_prep()
}

# Route Execution
if df is None:
    st.error("No active dataset loaded. Please check dataset/student_performance.csv.")
else:
    render_func = PAGE_DISPATCHER.get(page_selection)
    if render_func:
        render_func()
    else:
        st.warning(f"Page '{page_selection}' handler not found. Returning to Overview Dashboard.")
        render_dashboard(df)
