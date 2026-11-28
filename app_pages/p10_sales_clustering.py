"""
SmartLearn AI - Page 10: Syllabus Assignment 7 - Sales Data Clustering Lab
Fulfills Machine Learning Syllabus:
- Assignment 7: K-Means and Hierarchical Clustering on sales_data_sample.csv.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
from scipy.cluster.hierarchy import dendrogram

from src.clustering import fit_sales_clustering, SALES_CLUSTERING_FEATURES
from src.preprocessing import DATASET_DIR

def render_sales_clustering():
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Syllabus Practical Assignment 7 Focus</span>
            <h1>Assignment 7: Sales Data Clustering Laboratory</h1>
            <p>Unsupervised Segmentation using K-Means and Hierarchical Dendrograms on sales_data_sample.csv</p>
        </div>
    """, unsafe_allow_html=True)

    sales_path = os.path.join(DATASET_DIR, "sales_data_sample.csv")
    if not os.path.exists(sales_path):
        st.error("sales_data_sample.csv not found in dataset directory.")
        return

    df_sales_raw = pd.read_csv(sales_path)

    st.markdown("""
        <div class="custom-callout">
            <b>Curriculum Objective (Assignment 7):</b> Apply K-Means and/or Hierarchical Clustering algorithms 
            on the standard commercial retail transaction dataset <code>sales_data_sample.csv</code>. Analyze the 
            Within-Cluster Sum of Squares (Elbow method), compute silhouette separation, and construct a hierarchical dendrogram.
        </div>
    """, unsafe_allow_html=True)

    tab_overview, tab_kmeans, tab_hier = st.tabs([
        "📁 Dataset & Schema",
        "📍 K-Means Segmentation & Elbow",
        "🌳 Hierarchical Clustering & Dendrogram"
    ])

    with tab_overview:
        st.subheader("sales_data_sample.csv Preview")
        st.caption(f"Loaded {len(df_sales_raw)} retail transactions with {len(df_sales_raw.columns)} attributes.")
        st.dataframe(df_sales_raw.head(10), use_container_width=True)

        col_c1, col_c2, col_c3 = st.columns(3)
        col_c1.metric("Total Transactions", f"{len(df_sales_raw):,}")
        col_c2.metric("Total Revenue ($)", f"${df_sales_raw['SALES'].sum():,.2f}")
        col_c3.metric("Average Deal Value ($)", f"${df_sales_raw['SALES'].mean():,.2f}")

        st.markdown("#### Selected Features for Unsupervised Clustering:")
        st.table(pd.DataFrame({
            "Feature Name": SALES_CLUSTERING_FEATURES,
            "Description": [
                "Total units ordered in the transaction",
                "Unit price charged per item ($)",
                "Total gross sales revenue for the transaction ($)",
                "Manufacturer's Suggested Retail Price ($)"
            ]
        }))

    with tab_kmeans:
        st.subheader("K-Means Optimization on Sales Data")
        col_k, col_exp = st.columns([1, 2])
        with col_k:
            k_sales = st.slider("Select K Clusters for Sales:", 2, 6, 3, key="k_sales_slider")

        with st.spinner("Computing sales clustering and elbow metrics..."):
            sales_res = fit_sales_clustering(sales_path, n_clusters=k_sales)

        metrics = sales_res["metrics"]
        df_sales = sales_res["df_sales"]

        col_e, col_s = st.columns(2)
        with col_e:
            fig_elbow = px.line(
                x=metrics["k_values"],
                y=metrics["inertias"],
                markers=True,
                labels={"x": "Number of Clusters (K)", "y": "Inertia (WCSS)"},
                title="Elbow Curve for Sales Data (Inertia vs K)"
            )
            fig_elbow.add_vline(x=k_sales, line_dash="dash", line_color="#EF4444", annotation_text=f"Selected K={k_sales}")
            st.plotly_chart(fig_elbow, use_container_width=True)

        with col_s:
            fig_sil = px.bar(
                x=metrics["k_values"],
                y=metrics["silhouette_scores"],
                color=metrics["silhouette_scores"],
                color_continuous_scale="Teal",
                labels={"x": "Number of Clusters (K)", "y": "Silhouette Score"},
                title="Silhouette Separation Across K"
            )
            st.plotly_chart(fig_sil, use_container_width=True)

        st.markdown("#### 2D PCA Projections of Sales Clusters")
        fig_pca = px.scatter(
            df_sales,
            x="pca_x",
            y="pca_y",
            color=df_sales["cluster"].astype(str),
            hover_data=["ORDERNUMBER", "PRODUCTLINE", "QUANTITYORDERED", "SALES", "DEALSIZE"],
            title=f"Sales Transactions Partitioned into K={k_sales} Clusters"
        )
        st.plotly_chart(fig_pca, use_container_width=True)

        st.markdown("#### Cluster Centroids (Mean Metrics per Segment)")
        centroids_df = pd.DataFrame(sales_res["cluster_means"])
        st.table(centroids_df.style.format("{:.2f}", subset=SALES_CLUSTERING_FEATURES))

    with tab_hier:
        st.subheader("Hierarchical Agglomerative Clustering on Sales Data")
        st.caption("Ward's minimum variance hierarchical clustering dendrogram of retail orders.")

        hier_data = sales_res["hierarchical"]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        dendrogram(
            hier_data["linkage_matrix"],
            p=25,
            truncate_mode="lastp",
            leaf_rotation=90,
            leaf_font_size=9,
            show_contracted=True,
            ax=ax
        )
        ax.set_title("Sales Data Hierarchical Clustering Dendrogram (Ward Linkage, Euclidean Distance)")
        ax.set_xlabel("Agglomerated Transaction Sample Clusters")
        ax.set_ylabel("Ward Distance Metric Threshold")
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("""
            ##### Practical Analysis of Sales Dendrogram:
            - The horizontal axis shows cluster merge history.
            - The vertical height of each merger indicates the cophenetic distance between merged sub-clusters.
            - By choosing a vertical distance cutoff (e.g., at distance ~15-20), the retail dataset naturally divides into distinct order tiers:
              1. **Low-volume, regular pricing orders** (retail consumer orders).
              2. **High-quantity bulk distributor purchases** (wholesale channel).
              3. **High-value luxury product lines** (Classic and Vintage Car parts).
        """)

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    render_sales_clustering()

