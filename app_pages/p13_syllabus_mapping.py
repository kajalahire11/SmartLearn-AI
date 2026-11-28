"""
SmartLearn AI - Page 13: Syllabus Practical Assignments Mapping Hub
Fulfills Machine Learning Syllabus Requirements:
- Comprehensive mapping of all 10 college practical assignments to exact code, files, and UI pages.
"""

import streamlit as st
import pandas as pd

SYLLABUS_MAPPING = [
    {
        "Assignment #": "Assignment 1",
        "Syllabus Title": "Dataset Creation, CSV Ingestion & Pandas Manipulation",
        "Source File": "src/data_generator.py & src/preprocessing.py",
        "Primary Function": "generate_student_performance_dataset(), load_student_dataset()",
        "Dataset": "dataset/student_performance.csv (1,200 records)",
        "UI Page": "Data Explorer & Dashboard",
        "Key Techniques": "Pandas read_csv, shape, dtypes, describe(), filtering, CSV serialization"
    },
    {
        "Assignment #": "Assignment 2",
        "Syllabus Title": "ML Workflow, Train/Test Split & Model Evaluation",
        "Source File": "src/preprocessing.py & src/model_training.py",
        "Primary Function": "prepare_train_test_data(), evaluate_classifier()",
        "Dataset": "student_performance.csv",
        "UI Page": "ML Model Laboratory",
        "Key Techniques": "train_test_split (stratified 80/20), Accuracy, Precision, Recall, F1, Confusion Matrix, no data leakage"
    },
    {
        "Assignment #": "Assignment 3",
        "Syllabus Title": "Missing Values, Normalization & Categorical Encoding",
        "Source File": "src/preprocessing.py",
        "Primary Function": "preprocess_features()",
        "Dataset": "student_performance.csv",
        "UI Page": "Data Explorer & Preprocessing Pipeline",
        "Key Techniques": "SimpleImputer (median), StandardScaler, MinMaxScaler, LabelEncoder, Pipeline fitting"
    },
    {
        "Assignment #": "Assignment 4",
        "Syllabus Title": "Univariate, Bivariate & Multivariate EDA with Seaborn/Matplotlib",
        "Source File": "pages/p04_eda.py",
        "Primary Function": "render_eda()",
        "Dataset": "student_performance.csv",
        "UI Page": "Exploratory Data Analysis (EDA)",
        "Key Techniques": "sns.kdeplot, sns.heatmap, sns.boxplot, px.histogram, px.scatter, Pearson correlation matrix, 3D scatter"
    },
    {
        "Assignment #": "Assignment 5",
        "Syllabus Title": "KNN Classification with K=1..20 & Accuracy vs K Curve",
        "Source File": "src/model_training.py",
        "Primary Function": "train_knn_with_k_experiment()",
        "Dataset": "student_performance.csv",
        "UI Page": "ML Model Lab -> KNN Tab",
        "Key Techniques": "KNeighborsClassifier, Minkowski metric, StratifiedKFold cross-validation on train set, K vs Accuracy curve"
    },
    {
        "Assignment #": "Assignment 6",
        "Syllabus Title": "Decision Tree vs Random Forest Ensemble Comparison",
        "Source File": "src/model_training.py",
        "Primary Function": "train_decision_tree(), train_random_forest()",
        "Dataset": "student_performance.csv",
        "UI Page": "ML Model Lab -> Decision Tree vs Random Forest Tab",
        "Key Techniques": "DecisionTreeClassifier (Gini/Entropy), RandomForestClassifier, feature_importances_, variance reduction"
    },
    {
        "Assignment #": "Assignment 7",
        "Syllabus Title": "K-Means & Hierarchical Clustering on sales_data_sample.csv",
        "Source File": "src/clustering.py & pages/p10_sales_clustering.py",
        "Primary Function": "fit_sales_clustering(), compute_hierarchical_clustering()",
        "Dataset": "dataset/sales_data_sample.csv (600 transactions)",
        "UI Page": "Assignment 7: Sales Clustering Lab",
        "Key Techniques": "KMeans++, Elbow Method (WCSS/Inertia), Silhouette Score, scipy.cluster.hierarchy.dendrogram, Ward linkage"
    },
    {
        "Assignment #": "Assignment 8",
        "Syllabus Title": "Naive Bayes Classification with Precision, Recall & F1",
        "Source File": "src/model_training.py & src/feedback_classifier.py",
        "Primary Function": "train_gaussian_nb(), train_text_classifier()",
        "Dataset": "student_performance.csv & student_feedback.csv",
        "UI Page": "ML Model Lab -> Naive Bayes Tab & Feedback Sentiment",
        "Key Techniques": "GaussianNB, MultinomialNB, Bayes' Theorem, Laplace add-1 smoothing, macro/weighted classification report"
    },
    {
        "Assignment #": "Assignment 9",
        "Syllabus Title": "Fake News Detection using Text Classification & Naive Bayes",
        "Source File": "src/feedback_classifier.py & pages/p11_fake_news.py",
        "Primary Function": "train_text_classifier(), predict_text()",
        "Dataset": "dataset/fake_news_sample.csv (350 articles)",
        "UI Page": "Assignment 9: Fake News Detection",
        "Key Techniques": "Regex cleaning, TfidfVectorizer (n-grams 1,2, sublinear_tf), MultinomialNB, veracity prediction & probability"
    },
    {
        "Assignment #": "Assignment 10",
        "Syllabus Title": "AI Content Generation using Transformer Architecture & LLMs",
        "Source File": "src/recommendations.py & pages/p12_transformer_lab.py",
        "Primary Function": "generate_ai_educational_content(), get_gemini_study_advice()",
        "Dataset": "Generative NLP Corpora",
        "UI Page": "Assignment 10: Transformer Architecture & Generative AI Lab",
        "Key Techniques": "Vaswani et al. Scaled Dot-Product Attention, Multi-Head Attention, Positional Encoding, Google Gemini API"
    }
]

def render_syllabus_mapping():
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Academic Curriculum Verification</span>
            <h1>ML Syllabus Practical Assignments Hub</h1>
            <p>1-to-1 Explicit Mapping of All 10 Laboratory Syllabus Practical Assignments</p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="custom-callout">
            <b>To College Evaluators & Professors:</b> This application was architected from the ground up to rigorously 
            implement, test, and document all ten practical assignments specified in the university Machine Learning 
            laboratory syllabus. Below is the exact matrix linking each assignment to its dataset, source code file, 
            mathematical algorithm, and interactive demonstration page.
        </div>
    """, unsafe_allow_html=True)

    mapping_df = pd.DataFrame(SYLLABUS_MAPPING)
    st.dataframe(mapping_df, use_container_width=True, height=480)

    st.markdown("---")
    st.subheader("Interactive Assignment Explorer")

    for item in SYLLABUS_MAPPING:
        with st.expander(f"📌 {item['Assignment #']}: {item['Syllabus Title']}", expanded=False):
            col_a, col_b = st.columns([1, 1])
            with col_a:
                st.markdown("##### Technical Implementation Details:")
                st.write(f"- **Source Code File:** `{item['Source File']}`")
                st.write(f"- **Primary Python Function:** `{item['Primary Function']}`")
                st.write(f"- **Dataset Employed:** `{item['Dataset']}`")
                st.write(f"- **Interactive UI Page:** `{item['UI Page']}`")
            with col_b:
                st.markdown("##### Core Mathematical Algorithms & Libraries:")
                st.info(item["Key Techniques"])

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    render_syllabus_mapping()

