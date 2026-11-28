"""
SmartLearn AI - Page 1: Overview Dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def render_dashboard(df):
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Module 1 · Core Platform Overview</span>
            <h1>SmartLearn AI – Overview Dashboard</h1>
            <p>Intelligent Student Performance Analytics & Prediction System · Real-Time Academic Insights</p>
        </div>
    """, unsafe_allow_html=True)

    total_students = len(df)
    avg_score = df["final_exam_score"].mean()
    avg_attendance = df["attendance_percentage"].mean()
    pass_count = (df["final_exam_score"] >= 50.0).sum()
    pass_pct = (pass_count / total_students) * 100.0
    support_needed_count = (df["support_needed"] == "Yes").sum()

    # KPI Metric Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Total Records</div>
                <div class="metric-card-value">{total_students:,}</div>
                <div class="metric-card-sub">Active Students</div>
            </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Average Score</div>
                <div class="metric-card-value">{avg_score:.1f}%</div>
                <div class="metric-card-sub">Final Exam Mean</div>
            </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Avg Attendance</div>
                <div class="metric-card-value">{avg_attendance:.1f}%</div>
                <div class="metric-card-sub">Campus Lectures</div>
            </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Pass Rate</div>
                <div class="metric-card-value">{pass_pct:.1f}%</div>
                <div class="metric-card-sub">Score ≥ 50 Threshold</div>
            </div>
        """, unsafe_allow_html=True)
    with c5:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Support Needed</div>
                <div class="metric-card-value" style="color:#EF4444;">{support_needed_count}</div>
                <div class="metric-card-sub">Priority Interventions</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts Row 1
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Performance Tier Distribution")
        cat_counts = df["performance_category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]

        color_map = {
            "Distinction": "#10B981",
            "Good": "#3B82F6",
            "Pass": "#F59E0B",
            "Fail": "#EF4444"
        }

        fig_pie = px.pie(
            cat_counts,
            values="Count",
            names="Category",
            color="Category",
            color_discrete_map=color_map,
            hole=0.45,
            title="Student Distribution by Performance Category"
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(
            margin=dict(t=40, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.subheader("Attendance vs Final Exam Score")
        fig_att = px.scatter(
            df,
            x="attendance_percentage",
            y="final_exam_score",
            color="performance_category",
            color_discrete_map=color_map,
            hover_data=["student_id", "study_hours_per_day", "internal_marks"],
            labels={"attendance_percentage": "Attendance (%)", "final_exam_score": "Final Score (%)"},
            title="Correlation: Attendance vs Academic Achievement"
        )
        # 75% attendance university threshold line
        fig_att.add_vline(x=75, line_width=1.5, line_dash="dash", line_color="#EF4444", annotation_text="75% Min Target")
        fig_att.update_layout(
            margin=dict(t=40, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_att, use_container_width=True)

    # Charts Row 2
    col_study, col_box = st.columns([1, 1])

    with col_study:
        st.subheader("Study Hours vs Performance")
        fig_study = px.scatter(
            df,
            x="study_hours_per_day",
            y="final_exam_score",
            color="performance_category",
            color_discrete_map=color_map,
            labels={"study_hours_per_day": "Study Hours / Day", "final_exam_score": "Final Score (%)"},
            title="Impact of Daily Study Hours on Exam Score"
        )
        fig_study.update_layout(
            margin=dict(t=40, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_study, use_container_width=True)

    with col_box:
        st.subheader("Internal Assessment Distribution")
        fig_box = px.box(
            df,
            x="performance_category",
            y="internal_marks",
            color="performance_category",
            color_discrete_map=color_map,
            points="all",
            labels={"performance_category": "Performance Category", "internal_marks": "Internal Marks (out of 30)"},
            title="Internal Assessment Distribution by Final Tier"
        )
        fig_box.update_layout(
            margin=dict(t=40, b=20, l=20, r=20),
            showlegend=False
        )
        st.plotly_chart(fig_box, use_container_width=True)

    # At-Risk Students Section
    st.subheader("🚨 Students Requiring Academic Support (Intervention Priority)")
    st.caption("Students flagged based on predicted tier (Fail/Pass), low attendance (<65%), or sub-par foundational test scores.")
    
    at_risk_df = df[df["support_needed"] == "Yes"][
        ["student_id", "attendance_percentage", "study_hours_per_day", "previous_exam_score", "internal_marks", "final_exam_score", "performance_category"]
    ].sort_values(by="final_exam_score", ascending=True)

    st.dataframe(
        at_risk_df.style.background_gradient(subset=["final_exam_score", "attendance_percentage"], cmap="Reds_r"),
        use_container_width=True,
        height=280
    )

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from src.preprocessing import load_student_dataset
    df_sample = load_student_dataset()
    render_dashboard(df_sample)
