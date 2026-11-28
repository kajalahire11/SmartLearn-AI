"""
SmartLearn AI - Page 6: Student Clustering & Cohort Profiling
Fulfills Machine Learning Syllabus:
- Core Platform & Assignment 7 Fundamentals: K-Means, Elbow Method, Silhouette Scores,
  Hierarchical Clustering, Dendrograms, and Centroid Interpretation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram

from src.clustering import fit_student_kmeans, compute_hierarchical_clustering, STUDENT_CLUSTERING_FEATURES

def render_clustering(df):
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Module 6 · Unsupervised Learning</span>
            <h1>Student Clustering & Academic Profiling</h1>
            <p>K-Means Clustering, Elbow Heuristic, Silhouette Analysis, PCA Topology & Hierarchical Dendrograms</p>
        </div>
    """, unsafe_allow_html=True)

    tab_kmeans, tab_profiles, tab_dendro = st.tabs([
        "📍 K-Means & Cluster Optimization",
        "👥 Data-Driven Cohort Archetypes",
        "🌳 Hierarchical Clustering & Dendrogram"
    ])

    # Compute clustering dynamically based on user K
    with tab_kmeans:
        col_ctrl, col_info = st.columns([1, 2])
        with col_ctrl:
            selected_k = st.slider("Select Number of Clusters (K):", 2, 8, 4)
            st.caption("Default K=4 isolates distinct academic performance and effort patterns.")

        with col_info:
            st.markdown("""
                > **Pedagogical Principle:** Unsupervised clustering partitions $N$ student records into $K$ distinct
                > homogeneous cohorts by minimizing Within-Cluster Sum of Squares (WCSS):
                > $$\\arg\\min_S \\sum_{i=1}^k \\sum_{x \\in S_i} \\| x - \\mu_i \\|^2$$
            """)

        with st.spinner("Executing K-Means clustering and PCA projections..."):
            cluster_res = fit_student_kmeans(df, n_clusters=selected_k)

        metrics = cluster_res["metrics"]
        df_clustered = cluster_res["df_clustered"]

        # Elbow and Silhouette Curves
        col_e, col_s = st.columns(2)
        with col_e:
            fig_elbow = px.line(
                x=metrics["k_values"],
                y=metrics["inertias"],
                markers=True,
                labels={"x": "Number of Clusters (K)", "y": "Inertia (WCSS)"},
                title="Elbow Method: Inertia vs K"
            )
            fig_elbow.add_vline(x=selected_k, line_dash="dash", line_color="#EF4444", annotation_text=f"Current K={selected_k}")
            fig_elbow.update_layout(height=360, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_elbow, use_container_width=True)

        with col_s:
            fig_sil = px.bar(
                x=metrics["k_values"],
                y=metrics["silhouette_scores"],
                color=metrics["silhouette_scores"],
                color_continuous_scale="Viridis",
                labels={"x": "Number of Clusters (K)", "y": "Mean Silhouette Coefficient"},
                title="Silhouette Score Analysis Across K"
            )
            fig_sil.update_layout(height=360, margin=dict(t=40, b=20, l=20, r=20), showlegend=False)
            st.plotly_chart(fig_sil, use_container_width=True)

        st.markdown("---")
        st.subheader("Interactive 2D & 3D PCA Cluster Projections")
        st.caption("High-dimensional student academic characteristics projected onto orthogonal principal components.")

        col_2d, col_3d = st.columns(2)
        with col_2d:
            fig_pca2d = px.scatter(
                df_clustered,
                x="pca_x",
                y="pca_y",
                color=df_clustered["cluster"].astype(str),
                hover_data=["student_id", "attendance_percentage", "study_hours_per_day", "final_exam_score"],
                labels={"pca_x": f"PC1 ({cluster_res['pca_variance_2d'][0]*100:.1f}%)", "pca_y": f"PC2 ({cluster_res['pca_variance_2d'][1]*100:.1f}%)", "color": "Cluster"},
                title="2D Principal Component Space"
            )
            fig_pca2d.update_layout(height=420, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_pca2d, use_container_width=True)

        with col_3d:
            fig_pca3d = px.scatter_3d(
                df_clustered,
                x="pca_3d_x",
                y="pca_3d_y",
                z="pca_3d_z",
                color=df_clustered["cluster"].astype(str),
                hover_name="student_id",
                title="3D Principal Component Topology"
            )
            fig_pca3d.update_layout(height=420, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_pca3d, use_container_width=True)

    with tab_profiles:
        st.subheader("Data-Driven Cohort Archetypes & Centroid Analysis")
        st.caption("Crucial ML Rule: Cluster numbers do not automatically imply good or poor students. Archetypes are derived strictly from empirical centroid feature averages!")

        profiles = cluster_res["cluster_profiles"]
        for p in profiles:
            c_id = p["cluster_id"]
            arch = p["archetype"]
            size = p["size"]
            pct = p["percentage"]
            action = p["recommended_action"]
            means = p["means"]

            with st.expander(f"📌 Cluster {c_id}: {arch} ({size} Students · {pct}%)", expanded=True):
                col_m1, col_m2 = st.columns([1, 1])
                with col_m1:
                    st.markdown("##### Centroid Feature Averages:")
                    st.write(f"- **Study Hours / Day:** `{means['study_hours_per_day']} hrs` (Overall Mean: `{cluster_res['overall_means']['study_hours_per_day']}`)")
                    st.write(f"- **Attendance:** `{means['attendance_percentage']}%` (Overall Mean: `{cluster_res['overall_means']['attendance_percentage']}`)")
                    st.write(f"- **Previous Exam Score:** `{means['previous_exam_score']}/100` (Overall Mean: `{cluster_res['overall_means']['previous_exam_score']}`)")
                    st.write(f"- **Assignment Score:** `{means['assignment_score']}/100` (Overall Mean: `{cluster_res['overall_means']['assignment_score']}`)")
                    st.write(f"- **Internal Marks:** `{means['internal_marks']}/30` (Overall Mean: `{cluster_res['overall_means']['internal_marks']}`)")

                with col_m2:
                    st.markdown("##### Pedagogical Strategy & Institutional Action:")
                    st.info(action)

        st.markdown("#### Centroid Radar / Parallel Coordinates Analysis")
        means_rows = []
        for p in profiles:
            row = {"Cluster": f"Cluster {p['cluster_id']} ({p['archetype'][:16]}...)"}
            row.update(p["means"])
            means_rows.append(row)
        means_df = pd.DataFrame(means_rows)

        fig_par = px.parallel_coordinates(
            means_df,
            dimensions=STUDENT_CLUSTERING_FEATURES,
            color=list(range(len(profiles))),
            color_continuous_scale="Thermal",
            title="Cluster Centroid Coordinates Across Feature Axes"
        )
        fig_par.update_layout(height=360, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_par, use_container_width=True)

    with tab_dendro:
        st.subheader("Hierarchical Agglomerative Clustering & Dendrogram")
        st.caption("Bottom-up hierarchical clustering showing recursive pairwise cluster mergers according to distance and linkage criteria.")

        col_lm, col_dist = st.columns(2)
        with col_lm:
            linkage_choice = st.selectbox("Linkage Criterion:", ["ward", "complete", "average"])
        with col_dist:
            dist_choice = st.selectbox("Distance Metric:", ["euclidean"])

        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df[STUDENT_CLUSTERING_FEATURES])

        with st.spinner("Computing hierarchical linkage matrix..."):
            hier_res = compute_hierarchical_clustering(X_scaled, method=linkage_choice, metric=dist_choice, n_clusters=selected_k)

        fig, ax = plt.subplots(figsize=(10, 4.5))
        dendrogram(
            hier_res["linkage_matrix"],
            p=30,
            truncate_mode="lastp",
            leaf_rotation=90,
            leaf_font_size=9,
            show_contracted=True,
            ax=ax
        )
        ax.set_title(f"Hierarchical Clustering Dendrogram (Method: {linkage_choice.capitalize()}, Metric: {dist_choice.capitalize()})")
        ax.set_xlabel("Sample Clustered Index / Branch Size")
        ax.set_ylabel("Cophenetic Distance Threshold")
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("""
            ##### 💡 Understanding Linkage Criteria:
            - **Ward's Linkage:** Minimizes the total within-cluster variance. Pairs of clusters with minimum increase in variance are iteratively merged.
            - **Complete Linkage:** Considers the maximum pairwise distance between observations in two clusters (tends to find compact, spherical clusters).
            - **Average Linkage:** Considers the average pairwise distance between all points in two clusters (robust to outliers).
        """)

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from src.preprocessing import load_student_dataset
    df_sample = load_student_dataset()
    render_clustering(df_sample)

