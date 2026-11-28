"""
SmartLearn AI - Page 5: ML Model Laboratory & Model Evaluation Benchmark
Fulfills Machine Learning Syllabus:
- Assignment 2: Model evaluation, metrics explanation, confusion matrix.
- Assignment 5: KNN classification with K=1..20 and accuracy vs K curve.
- Assignment 6: Decision Tree and Random Forest comparison & feature importances.
- Assignment 8: Naive Bayes classification with precision, recall, and F1-score.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from src.preprocessing import MODELS_DIR
from src.model_training import train_all_models

def load_evaluation_cache():
    path = os.path.join(MODELS_DIR, "full_evaluation_results.joblib")
    if os.path.exists(path):
        return joblib.load(path)
    return None

def render_model_lab(df):
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Module 5 · Assignments 2, 5, 6, 8 Focus</span>
            <h1>Machine Learning Model Laboratory</h1>
            <p>Empirical Algorithm Comparison, Hyperparameter Curves, Feature Importance & Diagnostic Metrics</p>
        </div>
    """, unsafe_allow_html=True)

    results = load_evaluation_cache()
    if results is None:
        with st.spinner("Initializing models and calculating benchmark metrics..."):
            results = train_all_models(df)

    tab_summary, tab_knn, tab_trees, tab_nb, tab_metrics_guide = st.tabs([
        "🏆 Model Comparison Benchmark",
        "📍 KNN & Accuracy vs K Curve (Assignment 5)",
        "🌲 Decision Tree vs Random Forest (Assignment 6)",
        "🎲 Naive Bayes Evaluation (Assignment 8)",
        "📖 Metrics Theoretical Guide (Assignment 2)"
    ])

    with tab_summary:
        st.subheader("Model Comparison & Performance Summary")
        st.caption("All models trained with stratified 80/20 train/test split. Preprocessors fit strictly on train data to prevent data leakage.")

        comp_data = results["comparison_table"]
        comp_df = pd.DataFrame(comp_data)

        # Highlight best scores
        st.dataframe(
            comp_df.style.highlight_max(subset=["Test Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"], color="#DEF7EC")
                         .highlight_min(subset=["Training Time (ms)"], color="#E1EFFE")
                         .format({
                             "Train Accuracy": "{:.4f}",
                             "Test Accuracy": "{:.4f}",
                             "Precision (Macro)": "{:.4f}",
                             "Recall (Macro)": "{:.4f}",
                             "F1-Score (Macro)": "{:.4f}",
                             "Training Time (ms)": "{:.2f}"
                         }),
            use_container_width=True
        )

        st.markdown("#### Comparative Metrics Visualization")
        melted_df = comp_df.melt(
            id_vars=["Algorithm"],
            value_vars=["Test Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"],
            var_name="Metric",
            value_name="Score"
        )

        fig_comp = px.bar(
            melted_df,
            x="Metric",
            y="Score",
            color="Algorithm",
            barmode="group",
            text="Score",
            title="Comparison of Generalization Performance Across Algorithms"
        )
        fig_comp.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_comp.update_layout(yaxis_range=[0.0, 1.1], height=400, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_comp, use_container_width=True)

        st.markdown("#### Training Latency (Efficiency Comparison)")
        fig_time = px.bar(
            comp_df,
            x="Algorithm",
            y="Training Time (ms)",
            color="Algorithm",
            text="Training Time (ms)",
            title="Training Latency in Milliseconds (Lower is Faster)"
        )
        fig_time.update_traces(texttemplate="%{text:.1f} ms", textposition="outside")
        fig_time.update_layout(height=320, margin=dict(t=40, b=20, l=20, r=20), showlegend=False)
        st.plotly_chart(fig_time, use_container_width=True)

        if st.button("🔄 Retrain All Models on Current Dataset"):
            with st.spinner("Retraining all models with cross-validation..."):
                results = train_all_models(df)
                st.success("All models successfully retrained and cached!")
                st.rerun()

    with tab_knn:
        st.subheader("Syllabus Assignment 5: K-Nearest Neighbors & Accuracy vs K Curve")
        knn_res = results["knn"]
        k_exp = knn_res["k_experiment"]

        c_k1, c_k2, c_k3 = st.columns(3)
        c_k1.metric("Selected Best K", f"K = {knn_res['best_k']}")
        c_k2.metric("Best 5-Fold CV Accuracy", f"{k_exp['best_cv_score']:.4f}")
        c_k3.metric("Final Test Accuracy", f"{knn_res['test_accuracy']:.4f}")

        st.markdown("""
            > **Assignment 5 Requirement Met:**
            > We rigorously experimented with $K$ values from 1 to 20. The optimal $K$ is selected using
            > **5-Fold Stratified Cross-Validation strictly on the training set**, completely preventing test set snooping.
        """)

        # Curve: K vs Accuracy (Train vs CV vs Test)
        k_df = pd.DataFrame({
            "K Value": k_exp["k_values"],
            "Cross-Validation Accuracy (Train Folds)": k_exp["cv_accuracy"],
            "Training Set Accuracy": k_exp["train_accuracy"],
            "Holdout Test Accuracy": k_exp["test_accuracy"]
        })

        fig_k = go.Figure()
        fig_k.add_trace(go.Scatter(x=k_df["K Value"], y=k_df["Training Set Accuracy"], mode="lines+markers", name="Training Accuracy", line=dict(color="#94A3B8", dash="dot")))
        fig_k.add_trace(go.Scatter(x=k_df["K Value"], y=k_df["Cross-Validation Accuracy (Train Folds)"], mode="lines+markers", name="5-Fold CV Accuracy (Validation)", line=dict(color="#2563EB", width=3)))
        fig_k.add_trace(go.Scatter(x=k_df["K Value"], y=k_df["Holdout Test Accuracy"], mode="lines+markers", name="Test Accuracy", line=dict(color="#10B981", width=2)))

        fig_k.add_vline(x=knn_res['best_k'], line_width=1.5, line_dash="dash", line_color="#EF4444", annotation_text=f"Optimal K={knn_res['best_k']}")
        fig_k.update_layout(
            title="Accuracy vs K Value (1 to 20) with Bias-Variance Analysis",
            xaxis_title="K (Number of Nearest Neighbors)",
            yaxis_title="Classification Accuracy",
            xaxis=dict(tickmode="linear", tick0=1, dtick=1),
            height=440,
            margin=dict(t=40, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_k, use_container_width=True)

        st.markdown("""
            ##### 💡 Mathematical & Pedagogical Interpretation of K:
            - **Low K ($K=1, 2$):** The decision boundary is highly irregular and sensitive to individual training outliers. While Training Accuracy is 100% (or near 100%), the model suffers from **high variance (overfitting)**.
            - **Increasing K:** Smooths decision boundaries by taking a statistical consensus across local neighborhoods. Cross-validation accuracy peaks at the optimal tradeoff.
            - **Excessively High K ($K > 15$):** The neighborhood becomes too large, diluting local clusters with majority-class instances, causing **high bias (underfitting)**.
        """)

        # KNN Confusion Matrix
        st.markdown("#### KNN Confusion Matrix")
        cm_knn = np.array(knn_res["confusion_matrix"])
        classes = results["class_names"]
        fig_cm_knn = px.imshow(
            cm_knn,
            text_auto=True,
            x=classes,
            y=classes,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Class", y="True Class")
        )
        st.plotly_chart(fig_cm_knn, use_container_width=True)

    with tab_trees:
        st.subheader("Syllabus Assignment 6: Decision Tree & Random Forest Comparison")
        st.caption("Analyzing single-tree partitioning vs bagging ensemble diversity and feature importance ranking.")

        dt_res = results["dt"]
        rf_res = results["rf"]

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.markdown("##### 🌲 Decision Tree Classifier")
            st.write(f"- **Max Depth:** {dt_res['tree_depth']}")
            st.write(f"- **Leaf Nodes:** {dt_res['n_leaves']}")
            st.write(f"- **Test Accuracy:** {dt_res['test_accuracy']:.4f}")
            st.write(f"- **Macro F1:** {dt_res['f1_macro']:.4f}")
            st.write(f"- **Splitting Criterion:** Gini Impurity $I_G(p) = 1 - \\sum p_i^2$")
        with col_t2:
            st.markdown("##### 🌲🌲🌲 Random Forest Ensemble")
            st.write(f"- **Number of Estimators (B):** {rf_res['n_estimators']} Trees")
            st.write(r"- **Bootstrap Aggregation:** Enabled with random feature subsets ($\sqrt{D}$)")
            st.write(f"- **Test Accuracy:** {rf_res['test_accuracy']:.4f}")
            st.write(f"- **Macro F1:** {rf_res['f1_macro']:.4f}")
            st.write(r"- **Variance Reduction:** Proven mathematically via $\text{Var}(\bar{X}) = \rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$")

        st.markdown("#### Feature Importance Comparison: Decision Tree vs Random Forest")
        dt_feat_df = pd.DataFrame(dt_res["feature_importances"]).rename(columns={"importance": "DT Importance"})
        rf_feat_df = pd.DataFrame(rf_res["feature_importances"]).rename(columns={"importance": "RF Importance"})
        merged_feat = pd.merge(dt_feat_df, rf_feat_df, on="feature")

        fig_feat_comp = px.bar(
            merged_feat.melt(id_vars=["feature"], var_name="Model", value_name="Importance"),
            x="Importance",
            y="feature",
            color="Model",
            barmode="group",
            orientation="h",
            title="Gini Feature Importance Comparison (Single Tree vs Forest Ensemble)"
        )
        fig_feat_comp.update_layout(height=420, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_feat_comp, use_container_width=True)

        # Confusion Matrices
        c_cm1, c_cm2 = st.columns(2)
        with c_cm1:
            st.markdown("##### Decision Tree Confusion Matrix")
            fig_cm_dt = px.imshow(np.array(dt_res["confusion_matrix"]), text_auto=True, x=results["class_names"], y=results["class_names"], color_continuous_scale="Greens")
            st.plotly_chart(fig_cm_dt, use_container_width=True)
        with c_cm2:
            st.markdown("##### Random Forest Confusion Matrix")
            fig_cm_rf = px.imshow(np.array(rf_res["confusion_matrix"]), text_auto=True, x=results["class_names"], y=results["class_names"], color_continuous_scale="Teal")
            st.plotly_chart(fig_cm_rf, use_container_width=True)

    with tab_nb:
        st.subheader("Syllabus Assignment 8: Gaussian Naive Bayes Classification")
        st.caption("Probabilistic classification using Bayes' Theorem with continuous Gaussian likelihood distributions.")

        gnb_res = results["gnb"]
        c_n1, c_n2, c_n3 = st.columns(3)
        c_n1.metric("Gaussian NB Test Accuracy", f"{gnb_res['test_accuracy']:.4f}")
        c_n2.metric("Precision (Macro)", f"{gnb_res['precision_macro']:.4f}")
        c_n3.metric("Recall (Macro)", f"{gnb_res['recall_macro']:.4f}")

        st.markdown("""
            ##### Bayes' Theorem Formulation:
            $$P(C_k \\mid X) = \\frac{P(C_k) \\prod_{j=1}^D P(x_j \\mid C_k)}{P(X)}$$
            Where the continuous likelihood for feature $x_j$ given class $C_k$ is modeled as a normal density:
            $$P(x_j \\mid C_k) = \\frac{1}{\\sqrt{2\\pi\\sigma_{kj}^2}} \\exp\\left(-\\frac{(x_j - \\mu_{kj})^2}{2\\sigma_{kj}^2}\\right)$$
        """)

        st.markdown("#### Gaussian Naive Bayes Confusion Matrix")
        fig_cm_gnb = px.imshow(
            np.array(gnb_res["confusion_matrix"]),
            text_auto=True,
            x=results["class_names"],
            y=results["class_names"],
            color_continuous_scale="Purples",
            labels=dict(x="Predicted", y="True")
        )
        st.plotly_chart(fig_cm_gnb, use_container_width=True)

        st.markdown("#### Detailed Classification Report (Per-Class Precision, Recall, F1)")
        gnb_dict = gnb_res["classification_report_dict"]
        report_rows = []
        for cls in results["class_names"]:
            if cls in gnb_dict:
                report_rows.append({
                    "Class": cls,
                    "Precision": gnb_dict[cls]["precision"],
                    "Recall": gnb_dict[cls]["recall"],
                    "F1-Score": gnb_dict[cls]["f1-score"],
                    "Support": int(gnb_dict[cls]["support"])
                })
        st.table(pd.DataFrame(report_rows))

    with tab_metrics_guide:
        st.subheader("Syllabus Assignment 2: Comprehensive ML Evaluation Concepts")
        st.markdown("""
            ### 📐 Understanding Statistical Machine Learning Evaluation Metrics:

            1. **Accuracy:**
               $$\\text{Accuracy} = \\frac{TP + TN}{TP + TN + FP + FN}$$
               Measures total correct predictions. While simple, it is **misleading when classes are imbalanced** (e.g., if 90% of students pass, predicting 'Pass' blindly yields 90% accuracy).

            2. **Precision (Positive Predictive Value):**
               $$\\text{Precision} = \\frac{TP}{TP + FP}$$
               Answers: *Out of all students the model labeled as 'Fail' or 'At Risk', what fraction actually failed?*
               Crucial when false alarms carry high operational costs.

            3. **Recall (Sensitivity / True Positive Rate):**
               $$\\text{Recall} = \\frac{TP}{TP + FN}$$
               Answers: *Out of all students who truly failed, what percentage did the model successfully detect?*
               **In student early-warning systems, Recall is paramount!** Missing a student who needs academic intervention ($FN$) is far more dangerous than giving extra support to a student who passes ($FP$).

            4. **F1-Score (Harmonic Mean):**
               $$F_1 = 2 \\times \\frac{\\text{Precision} \\times \\text{Recall}}{\\text{Precision} + \\text{Recall}}$$
               Harmonizes precision and recall; severely penalizes models that sacrifice one for the other.

            5. **Confusion Matrix:**
               A 2D contingency table displaying True Positives, True Negatives, False Positives, and False Negatives, exposing cross-class confusion patterns.
        """)

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from src.preprocessing import load_student_dataset
    df_sample = load_student_dataset()
    render_model_lab(df_sample)

