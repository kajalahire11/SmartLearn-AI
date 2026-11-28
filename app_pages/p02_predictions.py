"""
SmartLearn AI - Page 2: Student Performance Prediction Engine
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.prediction import (
    predict_single_student,
    compare_all_models_for_student,
    predict_batch_students,
    MODEL_FILENAME_MAP
)
from src.report_generator import generate_student_pdf_report

def render_predictions(df):
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Module 2 · Predictive Analytics</span>
            <h1>Student Performance Prediction</h1>
            <p>Real-Time ML Classification, Multi-Model Comparison & Diagnostic Early Intervention</p>
        </div>
    """, unsafe_allow_html=True)

    tab_single, tab_batch = st.tabs(["🎯 Single Student Prediction", "📁 Batch CSV Predictions"])

    with tab_single:
        st.subheader("Student Academic Input Form")
        st.caption("Provide student academic parameters and personal attributes to evaluate predicted performance tier.")

        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown("##### 📚 Academic Metrics")
            attendance = st.slider("Attendance Percentage (%)", 40.0, 100.0, 82.5, 0.5)
            study_hours = st.slider("Daily Study Hours", 0.5, 12.0, 4.5, 0.2)
            prev_exam = st.number_input("Previous Semester Exam Score (0 - 100)", 0.0, 100.0, 72.0, 1.0)
            assignment = st.number_input("Assignment Score (0 - 100)", 0.0, 100.0, 78.0, 1.0)
            internal = st.number_input("Internal Assessment Marks (0 - 30)", 0.0, 30.0, 22.5, 0.5)

        with col_right:
            st.markdown("##### 👤 Demographic & Lifestyle Factors")
            col_a, col_b = st.columns(2)
            with col_a:
                age = st.selectbox("Age", list(range(17, 26)), index=3)
                gender = st.selectbox("Gender", ["Male", "Female", "Other"])
                internet = st.selectbox("Internet Access at Home", ["Yes", "No"])
            with col_b:
                parental_edu = st.selectbox(
                    "Parental Education Level",
                    ["High School", "Associate Degree", "Bachelor's", "Master's", "Doctorate"],
                    index=2
                )
                extracurricular = st.selectbox(
                    "Extracurricular Activities",
                    ["No", "Low", "Moderate", "High"],
                    index=2
                )
                sleep_hours = st.slider("Nightly Sleep Hours", 3.0, 10.0, 7.0, 0.5)

        st.markdown("---")
        c_mod, c_btn = st.columns([2, 1])
        with c_mod:
            model_choice = st.selectbox(
                "Select Machine Learning Model for Evaluation:",
                ["Random Forest (Recommended)", "K-Nearest Neighbors", "Decision Tree", "Gaussian Naive Bayes", "Compare All 4 Models"]
            )
        with c_btn:
            st.write("")
            st.write("")
            predict_btn = st.button("🚀 Predict Student Performance", type="primary", use_container_width=True)

        if predict_btn or "last_prediction" in st.session_state:
            student_payload = {
                "age": age,
                "gender": gender,
                "parental_education": parental_edu,
                "internet_access": internet,
                "extracurricular_participation": extracurricular,
                "study_hours_per_day": study_hours,
                "attendance_percentage": attendance,
                "sleep_hours": sleep_hours,
                "previous_exam_score": prev_exam,
                "assignment_score": assignment,
                "internal_marks": internal
            }

            if model_choice == "Compare All 4 Models":
                st.subheader("Multi-Model Comparative Prediction")
                comparison_results = compare_all_models_for_student(student_payload)
                
                rows = []
                for m_name, res in comparison_results.items():
                    if "error" not in res:
                        rows.append({
                            "Algorithm": m_name,
                            "Predicted Tier": res["predicted_category"],
                            "Model Confidence": f"{res['confidence']:.1f}%",
                            "Support Needed": res["support_needed"]
                        })
                st.table(pd.DataFrame(rows))
                active_res = comparison_results.get("Random Forest", list(comparison_results.values())[0])
            else:
                clean_model_name = model_choice.replace(" (Recommended)", "")
                active_res = predict_single_student(student_payload, model_name=clean_model_name)

            st.session_state["last_prediction"] = active_res
            st.session_state["last_student_payload"] = student_payload

            # Display Results Cards
            pred_tier = active_res["predicted_category"]
            conf = active_res["confidence"]
            support = active_res["support_needed"]

            badge_colors = {
                "Distinction": ("#DEF7EC", "#03543F"),
                "Good": ("#E1EFFE", "#1E429F"),
                "Pass": ("#FEF3C7", "#92400E"),
                "Fail": ("#FDE8E8", "#9B1C1C")
            }
            bg_col, txt_col = badge_colors.get(pred_tier, ("#F1F5F9", "#0F172A"))

            st.markdown("### Prediction Outcome")
            r1, r2, r3 = st.columns(3)
            with r1:
                st.markdown(f"""
                    <div style="background:{bg_col}; border:1px solid {txt_col}; border-radius:10px; padding:1.2rem; text-align:center;">
                        <span style="font-size:0.8rem; text-transform:uppercase; font-weight:700; color:{txt_col};">Predicted Performance Tier</span>
                        <div style="font-size:2rem; font-weight:800; color:{txt_col}; margin-top:0.3rem;">{pred_tier.upper()}</div>
                    </div>
                """, unsafe_allow_html=True)
            with r2:
                st.markdown(f"""
                    <div class="metric-card" style="text-align:center;">
                        <div class="metric-card-title">Prediction Confidence</div>
                        <div class="metric-card-value" style="color:#2563EB;">{conf:.1f}%</div>
                        <div class="metric-card-sub">Posterior Probability</div>
                    </div>
                """, unsafe_allow_html=True)
            with r3:
                sup_col = "#EF4444" if support == "Yes" else "#10B981"
                st.markdown(f"""
                    <div class="metric-card" style="text-align:center;">
                        <div class="metric-card-title">Intervention Required?</div>
                        <div class="metric-card-value" style="color:{sup_col};">{support.upper()}</div>
                        <div class="metric-card-sub">Academic Early Warning</div>
                    </div>
                """, unsafe_allow_html=True)

            # Class Probability Distribution
            if active_res.get("class_probabilities"):
                st.markdown("#### Class Probabilities Breakdown")
                prob_df = pd.DataFrame(
                    list(active_res["class_probabilities"].items()),
                    columns=["Performance Tier", "Probability (%)"]
                ).sort_values(by="Probability (%)", ascending=True)

                fig_prob = px.bar(
                    prob_df,
                    x="Probability (%)",
                    y="Performance Tier",
                    orientation="h",
                    color="Performance Tier",
                    color_discrete_map={
                        "Distinction": "#10B981", "Good": "#3B82F6", "Pass": "#F59E0B", "Fail": "#EF4444"
                    },
                    text="Probability (%)"
                )
                fig_prob.update_layout(height=240, margin=dict(t=20, b=20, l=20, r=20), showlegend=False)
                fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                st.plotly_chart(fig_prob, use_container_width=True)

            # Feature Attribution Breakdown
            st.markdown("#### Feature Influence Analysis (Deviation from Cohort Norm)")
            feat_contrib = active_res.get("feature_contributions", [])
            if feat_contrib:
                f_df = pd.DataFrame(feat_contrib)
                fig_feat = px.bar(
                    f_df,
                    x="z_score",
                    y="feature",
                    orientation="h",
                    color="impact",
                    color_discrete_map={"Positive": "#10B981", "Negative": "#EF4444", "Neutral": "#94A3B8"},
                    labels={"z_score": "Standardized Deviation (Z-Score)", "feature": "Academic Feature"},
                    title="Student Features vs Cohort Standard Normal Score"
                )
                fig_feat.update_layout(height=320, margin=dict(t=30, b=20, l=20, r=20))
                st.plotly_chart(fig_feat, use_container_width=True)

            # Support & Recommendations
            st.markdown("#### 💡 Diagnostic Insights & Tailored Action Plan")
            if active_res["support_reasons"]:
                st.warning("⚠️ Critical Risk Factors Identified:")
                for r in active_res["support_reasons"]:
                    st.write(f"- {r}")

            st.success("✅ Recommended Action Steps:")
            for rec in active_res["recommendations"]:
                st.write(f"• {rec}")

            # PDF Report Download Button
            pdf_bytes = generate_student_pdf_report(student_payload, active_res)
            st.download_button(
                label="📄 Download Official Student Diagnostic Report (PDF)",
                data=pdf_bytes,
                file_name=f"SmartLearn_Diagnostic_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    with tab_batch:
        st.subheader("Batch Student Performance Evaluation")
        st.caption("Upload a custom CSV file containing student records to perform automated predictions on all rows.")

        uploaded_file = st.file_uploader("Upload Student Dataset CSV", type=["csv"], key="batch_upload")
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.write(f"Loaded {len(batch_df)} rows and {len(batch_df.columns)} columns.")
                st.dataframe(batch_df.head(5), use_container_width=True)

                batch_model = st.selectbox(
                    "Model to use for Batch Prediction:",
                    ["Random Forest", "K-Nearest Neighbors", "Decision Tree", "Gaussian Naive Bayes"],
                    key="batch_model_sel"
                )

                if st.button("⚡ Run Batch Predictions", type="primary"):
                    with st.spinner("Processing batch predictions..."):
                        pred_df = predict_batch_students(batch_df, model_name=batch_model)
                        st.success(f"Batch prediction complete! Evaluated {len(pred_df)} students.")
                        
                        st.dataframe(pred_df.head(10), use_container_width=True)
                        
                        csv_data = pred_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download Batch Predictions as CSV",
                            data=csv_data,
                            file_name="SmartLearn_Batch_Predictions.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
            except Exception as e:
                st.error(f"Error processing uploaded CSV: {str(e)}")
        else:
            st.info("Tip: You can download the sample student dataset from the Data Explorer page to test batch predictions.")

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from src.preprocessing import load_student_dataset
    df_sample = load_student_dataset()
    render_predictions(df_sample)

