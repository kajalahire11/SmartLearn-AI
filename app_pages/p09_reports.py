"""
SmartLearn AI - Page 9: Reports & Downloads Center
Fulfills Machine Learning Requirements:
- Export filtered student records, predictions, model benchmarks as CSV and PDF.
"""

import os
import streamlit as st
import pandas as pd
import joblib

from src.preprocessing import MODELS_DIR, DATASET_DIR
from src.report_generator import generate_student_pdf_report, generate_model_benchmark_pdf

def render_reports(df):
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Module 9 · Documentation & Data Export</span>
            <h1>Reports & Data Export Center</h1>
            <p>Download Student Performance Archives, Empirical Benchmarks, and Diagnostic PDF Reports</p>
        </div>
    """, unsafe_allow_html=True)

    tab_data_dl, tab_model_dl, tab_pdf_dl = st.tabs([
        "📥 Dataset & Records Export",
        "📊 Model Benchmarks Export",
        "📄 Diagnostic PDF Generator"
    ])

    with tab_data_dl:
        st.subheader("Student Performance Dataset Export (CSV)")
        st.caption("Download the complete or filtered student performance dataset for external analysis or academic reporting.")

        c1, c2 = st.columns(2)
        with c1:
            cat_filter = st.multiselect("Select Categories to Include:", df["performance_category"].unique(), default=list(df["performance_category"].unique()))
        with c2:
            support_only = st.checkbox("Include ONLY Students Requiring Academic Support", value=False)

        export_df = df[df["performance_category"].isin(cat_filter)].copy()
        if support_only:
            export_df = export_df[export_df["support_needed"] == "Yes"]

        st.write(f"Prepared **{len(export_df)}** student records for download.")
        st.dataframe(export_df.head(10), use_container_width=True)

        csv_bytes = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Selected Dataset as CSV",
            data=csv_bytes,
            file_name="SmartLearn_Student_Performance_Records.csv",
            mime="text/csv",
            type="primary"
        )

    with tab_model_dl:
        st.subheader("Machine Learning Benchmark Export")
        st.caption("Export empirical performance metrics across KNN, Decision Tree, Random Forest, and Gaussian Naive Bayes.")

        comp_path = os.path.join(MODELS_DIR, "models_comparison.joblib")
        if os.path.exists(comp_path):
            comp_df = joblib.load(comp_path)
            st.dataframe(comp_df, use_container_width=True)

            csv_bench = comp_df.to_csv(index=False).encode("utf-8")
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                st.download_button(
                    label="📊 Download Benchmark Table as CSV",
                    data=csv_bench,
                    file_name="SmartLearn_ML_Benchmark.csv",
                    mime="text/csv"
                )
            with col_b2:
                pdf_bench_bytes = generate_model_benchmark_pdf(comp_df)
                st.download_button(
                    label="📄 Download Benchmark Report as PDF",
                    data=pdf_bench_bytes,
                    file_name="SmartLearn_ML_Benchmark.pdf",
                    mime="application/pdf"
                )
        else:
            st.warning("Model comparison cache not found. Please train models in Model Lab first.")

    with tab_pdf_dl:
        st.subheader("Individual Student Diagnostic PDF Generator")
        st.caption("Generate an official, print-ready PDF academic diagnostic report with personalized intervention strategies.")

        if "last_prediction" in st.session_state and "last_student_payload" in st.session_state:
            active_res = st.session_state["last_prediction"]
            student_payload = st.session_state["last_student_payload"]

            st.success(f"Latest prediction session found for: Tier **{active_res['predicted_category']}** (Confidence: {active_res['confidence']:.1f}%)")
            
            pdf_bytes = generate_student_pdf_report(student_payload, active_res)
            st.download_button(
                label="📄 Download Official Student Diagnostic Report (PDF)",
                data=pdf_bytes,
                file_name="SmartLearn_Student_Diagnostic_Report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True
            )
        else:
            st.info("Tip: Run a student prediction on the 'Student Performance Prediction' page to generate an active diagnostic report. Alternatively, click below to generate a sample benchmark report.")
            sample_payload = {
                "age": 20, "gender": "Female", "parental_education": "Bachelor's", "internet_access": "Yes",
                "extracurricular_participation": "Moderate", "study_hours_per_day": 3.5, "attendance_percentage": 71.0,
                "sleep_hours": 6.0, "previous_exam_score": 55.0, "assignment_score": 68.0, "internal_marks": 17.0
            }
            sample_pred = {
                "predicted_category": "Pass", "confidence": 76.5, "model_used": "Random Forest",
                "support_needed": "Yes", "recommendations": [
                    "Increase lecture attendance from 71% to >75% threshold.",
                    "Adopt 90-minute daily problem-solving sessions.",
                    "Prioritize continuous assessment assignments to boost internal marks."
                ]
            }
            sample_pdf = generate_student_pdf_report(sample_payload, sample_pred)
            st.download_button(
                label="📄 Download Sample Student Diagnostic Report (PDF)",
                data=sample_pdf,
                file_name="SmartLearn_Sample_Student_Report.pdf",
                mime="application/pdf"
            )

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from src.preprocessing import load_student_dataset
    df_sample = load_student_dataset()
    render_reports(df_sample)

