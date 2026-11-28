"""
Unit Tests for Clustering Engine & Sales Segmentation
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.clustering import fit_student_kmeans, fit_sales_clustering
from src.preprocessing import load_student_dataset

def test_student_kmeans_clustering():
    df = load_student_dataset()
    res = fit_student_kmeans(df, n_clusters=4)
    assert res["n_clusters"] == 4
    assert len(res["cluster_profiles"]) == 4
    assert "pca_x" in res["df_clustered"].columns
    assert "pca_y" in res["df_clustered"].columns
    assert len(res["metrics"]["inertias"]) == 9  # K=2..10

def test_sales_clustering_assignment_7():
    res = fit_sales_clustering(n_clusters=3)
    assert res["n_clusters"] == 3
    assert len(res["cluster_means"]) == 3
    assert "hierarchical" in res
    assert "linkage_matrix" in res["hierarchical"]

