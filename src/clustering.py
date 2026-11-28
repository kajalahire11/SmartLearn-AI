"""
SmartLearn AI - Clustering Engine (K-Means & Hierarchical Clustering)
Fulfills Machine Learning Syllabus:
- Core Platform: Student academic segmentation & profile discovery.
- Assignment 7: K-Means and Hierarchical Clustering on sales_data_sample.csv.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram

from src.preprocessing import load_student_dataset, MODELS_DIR, DATASET_DIR

STUDENT_CLUSTERING_FEATURES = [
    "study_hours_per_day",
    "attendance_percentage",
    "previous_exam_score",
    "assignment_score",
    "internal_marks"
]

SALES_CLUSTERING_FEATURES = [
    "QUANTITYORDERED",
    "PRICEEACH",
    "SALES",
    "MSRP"
]

def compute_elbow_and_silhouette(X_scaled, k_range=range(2, 11)):
    """
    Computes Elbow curve (Inertia / WCSS) and Silhouette scores across K values.
    """
    inertias = []
    silhouette_scores = []
    calinski_scores = []
    davies_scores = []

    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouette_scores.append(float(silhouette_score(X_scaled, labels)))
        calinski_scores.append(float(calinski_harabasz_score(X_scaled, labels)))
        davies_scores.append(float(davies_bouldin_score(X_scaled, labels)))

    return {
        "k_values": list(k_range),
        "inertias": inertias,
        "silhouette_scores": silhouette_scores,
        "calinski_scores": calinski_scores,
        "davies_scores": davies_scores
    }

def fit_student_kmeans(df=None, n_clusters=4):
    """
    Performs K-Means clustering on student academic features.
    Computes PCA 2D/3D projections and generates data-driven cluster profiles.
    """
    if df is None:
        df = load_student_dataset()

    X = df[STUDENT_CLUSTERING_FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow and Silhouette metrics
    metrics = compute_elbow_and_silhouette(X_scaled)

    # Fit target K-Means
    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=42)
    cluster_labels = kmeans.fit_predict(X_scaled)

    df_clustered = df.copy()
    df_clustered["cluster"] = cluster_labels

    # 2D and 3D PCA for visualization
    pca_2d = PCA(n_components=2, random_state=42)
    coords_2d = pca_2d.fit_transform(X_scaled)
    df_clustered["pca_x"] = coords_2d[:, 0]
    df_clustered["pca_y"] = coords_2d[:, 1]

    pca_3d = PCA(n_components=3, random_state=42)
    coords_3d = pca_3d.fit_transform(X_scaled)
    df_clustered["pca_3d_x"] = coords_3d[:, 0]
    df_clustered["pca_3d_y"] = coords_3d[:, 1]
    df_clustered["pca_3d_z"] = coords_3d[:, 2]

    # Cluster profiling: compute centroid feature means
    cluster_profiles = []
    overall_means = df[STUDENT_CLUSTERING_FEATURES].mean().to_dict()

    for c in range(n_clusters):
        c_subset = df_clustered[df_clustered["cluster"] == c]
        c_means = c_subset[STUDENT_CLUSTERING_FEATURES].mean().to_dict()
        size = len(c_subset)
        pct = (size / len(df)) * 100

        # Data-driven descriptive persona based on feature comparisons
        score_diff = c_means["previous_exam_score"] - overall_means["previous_exam_score"]
        att_diff = c_means["attendance_percentage"] - overall_means["attendance_percentage"]
        study_diff = c_means["study_hours_per_day"] - overall_means["study_hours_per_day"]

        if score_diff > 5 and att_diff > 3:
            archetype = "High-Achieving Consistent Performers"
            action = "Offer advanced research projects, leadership mentoring, and competitive contest prep."
        elif att_diff < -8 or score_diff < -8:
            archetype = "At-Risk / Academic Support Priority"
            action = "Immediate remedial coaching, mandatory attendance monitoring, and foundation review."
        elif study_diff > 0.5 and score_diff < 0:
            archetype = "Effort-Rich / Technique-Constrained Students"
            action = "Focus on effective exam-taking strategies, conceptual problem-solving, and active recall."
        else:
            archetype = "Moderate / Balanced Steady Learners"
            action = "Targeted interventions on weak subjects, structured weekly milestones, and peer study groups."

        cluster_profiles.append({
            "cluster_id": c,
            "archetype": archetype,
            "recommended_action": action,
            "size": size,
            "percentage": round(pct, 1),
            "means": {k: round(v, 2) for k, v in c_means.items()}
        })

    result = {
        "df_clustered": df_clustered,
        "n_clusters": n_clusters,
        "metrics": metrics,
        "cluster_profiles": cluster_profiles,
        "overall_means": {k: round(v, 2) for k, v in overall_means.items()},
        "pca_variance_2d": pca_2d.explained_variance_ratio_.tolist(),
        "pca_variance_3d": pca_3d.explained_variance_ratio_.tolist(),
        "kmeans_model": kmeans,
        "scaler": scaler
    }

    # Save artifacts
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(kmeans, os.path.join(MODELS_DIR, "kmeans_student_model.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "kmeans_student_scaler.joblib"))
    return result

def compute_hierarchical_clustering(X_scaled, method="ward", metric="euclidean", n_clusters=4):
    """
    Computes Scipy Linkage Matrix for Dendrogram visualization and Agglomerative cluster labels.
    """
    # Sample if X is very large to keep dendrogram legible and fast
    if len(X_scaled) > 250:
        indices = np.random.RandomState(42).choice(len(X_scaled), size=200, replace=False)
        X_sample = X_scaled[indices]
    else:
        X_sample = X_scaled

    linkage_matrix = linkage(X_sample, method=method, metric=metric)

    # Agglomerative labels on full set
    agg = AgglomerativeClustering(n_clusters=n_clusters, metric=metric, linkage=method)
    labels = agg.fit_predict(X_scaled)

    return {
        "linkage_matrix": linkage_matrix,
        "labels": labels,
        "method": method,
        "metric": metric,
        "n_clusters": n_clusters
    }

def fit_sales_clustering(file_path=None, n_clusters=3):
    """
    Syllabus Assignment 7:
    Applies K-Means and Hierarchical Clustering on sales_data_sample.csv.
    """
    if file_path is None:
        file_path = os.path.join(DATASET_DIR, "sales_data_sample.csv")

    df_sales = pd.read_csv(file_path)
    X = df_sales[SALES_CLUSTERING_FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    metrics = compute_elbow_and_silhouette(X_scaled)

    # K-Means
    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    df_sales["cluster"] = clusters

    # PCA 2D
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df_sales["pca_x"] = coords[:, 0]
    df_sales["pca_y"] = coords[:, 1]

    # Hierarchical
    hier = compute_hierarchical_clustering(X_scaled, method="ward", n_clusters=n_clusters)

    # Centroid analysis
    cluster_means = df_sales.groupby("cluster")[SALES_CLUSTERING_FEATURES].mean().reset_index()

    return {
        "df_sales": df_sales,
        "metrics": metrics,
        "cluster_means": cluster_means.to_dict(orient="records"),
        "hierarchical": hier,
        "n_clusters": n_clusters
    }

if __name__ == "__main__":
    print("Fitting Student K-Means clustering...")
    res_student = fit_student_kmeans()
    print(f"Student clustering done. Identified {len(res_student['cluster_profiles'])} archetypes.")

    print("\nFitting Sales Data clustering (Assignment 7)...")
    res_sales = fit_sales_clustering()
    print(f"Sales clustering done. Centroid summaries generated.")

