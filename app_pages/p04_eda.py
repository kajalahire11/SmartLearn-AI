"""
SmartLearn AI - Page 4: Exploratory Data Analysis (EDA)
Fulfills Machine Learning Syllabus:
- Assignment 4: Univariate, Bivariate, and Multivariate EDA using Matplotlib, Seaborn, and Plotly.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from src.preprocessing import NUMERICAL_COLS, CATEGORICAL_COLS

def render_eda(df):
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Module 4 · Syllabus Assignment 4 Focus</span>
            <h1>Exploratory Data Analysis (EDA)</h1>
            <p>Univariate Distributions, Bivariate Relationships, Multivariate Correlation & Statistical Visualization</p>
        </div>
    """, unsafe_allow_html=True)

    tab_uni, tab_bi, tab_multi, tab_sns = st.tabs([
        "📊 Univariate Analysis",
        "📈 Bivariate Relationships",
        "🌐 Multivariate & Heatmaps",
        "🎨 Seaborn & Matplotlib Lab (Assignment 4)"
    ])

    with tab_uni:
        st.subheader("Univariate Distribution Analysis")
        st.caption("Inspect probability density distributions, skewness, outliers, and variance of individual academic features.")

        col_feat, col_bins = st.columns([2, 1])
        with col_feat:
            num_feat = st.selectbox("Select Numerical Feature for Distribution Analysis:", NUMERICAL_COLS + ["final_exam_score"])
        with col_bins:
            n_bins = st.slider("Number of Histogram Bins:", 10, 50, 25)

        col_h, col_b = st.columns(2)
        with col_h:
            fig_hist = px.histogram(
                df,
                x=num_feat,
                nbins=n_bins,
                marginal="box",
                color="performance_category",
                color_discrete_map={"Distinction": "#10B981", "Good": "#3B82F6", "Pass": "#F59E0B", "Fail": "#EF4444"},
                title=f"Distribution & Density of {num_feat.replace('_', ' ').title()}"
            )
            fig_hist.update_layout(margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_b:
            fig_cdf = px.ecdf(
                df,
                x=num_feat,
                color="performance_category",
                color_discrete_map={"Distinction": "#10B981", "Good": "#3B82F6", "Pass": "#F59E0B", "Fail": "#EF4444"},
                title=f"Empirical Cumulative Distribution Function (ECDF) for {num_feat.replace('_', ' ').title()}"
            )
            fig_cdf.update_layout(margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_cdf, use_container_width=True)

        st.markdown("#### Categorical Attributes Distribution")
        cat_feat = st.selectbox("Select Categorical Feature:", CATEGORICAL_COLS + ["performance_category", "support_needed"])
        cat_counts = df[cat_feat].value_counts().reset_index()
        cat_counts.columns = [cat_feat, "Count"]

        fig_bar = px.bar(
            cat_counts,
            x=cat_feat,
            y="Count",
            color=cat_feat,
            text="Count",
            title=f"Frequency Breakdown: {cat_feat.replace('_', ' ').title()}"
        )
        fig_bar.update_layout(height=320, margin=dict(t=40, b=20, l=20, r=20), showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with tab_bi:
        st.subheader("Bivariate Association & Feature Comparisons")
        st.caption("Examine how pairs of variables interact, identifying non-linear patterns, clusters, and predictive power.")

        c1, c2, c3 = st.columns(3)
        with c1:
            x_var = st.selectbox("X-Axis Feature:", NUMERICAL_COLS, index=2)
        with c2:
            y_var = st.selectbox("Y-Axis Feature:", NUMERICAL_COLS + ["final_exam_score"], index=len(NUMERICAL_COLS))
        with c3:
            color_var = st.selectbox("Color By:", ["performance_category", "gender", "internet_access", "support_needed"])

        fig_scatter = px.scatter(
            df,
            x=x_var,
            y=y_var,
            color=color_var,
            hover_data=["student_id"],
            title=f"Bivariate Scatter: {x_var.replace('_', ' ').title()} vs {y_var.replace('_', ' ').title()}"
        )
        fig_scatter.update_layout(height=450, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown("#### Categorical vs Numerical Impact (Box & Violin Analysis)")
        v_cat = st.selectbox("Categorical Grouping:", CATEGORICAL_COLS, index=1)
        v_num = st.selectbox("Target Continuous Metric:", ["final_exam_score", "internal_marks", "attendance_percentage"])

        fig_violin = px.violin(
            df,
            x=v_cat,
            y=v_num,
            color=v_cat,
            box=True,
            points="all",
            title=f"{v_num.replace('_', ' ').title()} across {v_cat.replace('_', ' ').title()}"
        )
        fig_violin.update_layout(height=400, margin=dict(t=40, b=20, l=20, r=20), showlegend=False)
        st.plotly_chart(fig_violin, use_container_width=True)

    with tab_multi:
        st.subheader("Multivariate Correlation & Interaction Analysis")
        st.caption("Comprehensive correlation matrix evaluating Pearson correlation coefficients ($r$) between all continuous student attributes.")

        corr_cols = NUMERICAL_COLS + ["final_exam_score"]
        corr_matrix = df[corr_cols].corr()

        fig_corr = px.imshow(
            corr_matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            origin="lower",
            title="Pearson Correlation Matrix (All Numerical Features)"
        )
        fig_corr.update_layout(height=520, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("#### 3D Multivariate Feature Space")
        fig_3d = px.scatter_3d(
            df,
            x="attendance_percentage",
            y="study_hours_per_day",
            z="final_exam_score",
            color="performance_category",
            color_discrete_map={"Distinction": "#10B981", "Good": "#3B82F6", "Pass": "#F59E0B", "Fail": "#EF4444"},
            hover_name="student_id",
            title="3D Student Feature Topology (Attendance × Study Hours × Final Score)"
        )
        fig_3d.update_layout(height=550, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_3d, use_container_width=True)

    with tab_sns:
        st.subheader("Matplotlib & Seaborn Syllabus Laboratory (Assignment 4)")
        st.markdown("""
            > **Curriculum Requirement:** Assignment 4 specifically expects static exploratory visualizations generated
            > using Python's fundamental scientific visualization libraries: **Matplotlib** and **Seaborn**.
        """)

        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("##### 1. Seaborn Pairwise Joint Distribution")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.kdeplot(
                data=df,
                x="study_hours_per_day",
                y="final_exam_score",
                hue="performance_category",
                fill=True,
                palette="tab10",
                alpha=0.5,
                ax=ax
            )
            ax.set_title("Seaborn Bivariate Bivariate Density (KDE)")
            st.pyplot(fig)
            plt.close(fig)

        with col_s2:
            st.markdown("##### 2. Seaborn Clustered Heatmap")
            fig, ax = plt.subplots(figsize=(6, 4))
            corr_sub = df[["attendance_percentage", "study_hours_per_day", "previous_exam_score", "internal_marks", "final_exam_score"]].corr()
            sns.heatmap(corr_sub, annot=True, fmt=".2f", cmap="Blues", cbar=True, ax=ax)
            ax.set_title("Seaborn Annotated Correlation Heatmap")
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("##### 3. Multi-Subplot Categorical Boxplots")
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        sns.boxplot(data=df, x="internet_access", y="final_exam_score", hue="internet_access", palette="Set2", legend=False, ax=axes[0])
        axes[0].set_title("Final Score vs Internet Access")

        sns.boxplot(data=df, x="extracurricular_participation", y="final_exam_score", hue="extracurricular_participation", palette="Pastel1", legend=False, ax=axes[1])
        axes[1].set_title("Score vs Extracurriculars")

        sns.boxplot(data=df, x="parental_education", y="final_exam_score", hue="parental_education", palette="Blues", legend=False, ax=axes[2])
        axes[2].set_title("Score vs Parental Education")
        axes[2].tick_params(axis='x', rotation=35)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from src.preprocessing import load_student_dataset
    df_sample = load_student_dataset()
    render_eda(df_sample)
