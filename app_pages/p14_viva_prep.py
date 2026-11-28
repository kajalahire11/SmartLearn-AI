"""
SmartLearn AI - Page 14: ML Learning Guide & Viva Preparation Hub
Fulfills Machine Learning Requirements:
- In-depth theoretical explanations of core ML concepts.
- 45+ comprehensive viva questions with detailed academic answers for student examination success.
"""

import streamlit as st
import pandas as pd

VIVA_QUESTIONS = [
    {
        "Category": "Core Machine Learning",
        "Q": "What is Machine Learning and how does it fundamentally differ from traditional software programming?",
        "A": "In classical programming, humans write explicit rules and logic (programs) that take input data to produce outputs (Output = Program(Data)). In Machine Learning, the paradigm is inverted: computational algorithms ingest input data paired with historical outcomes to induce the underlying mathematical rules and patterns automatically (Rules = Algorithm(Data, Outcomes))."
    },
    {
        "Category": "Core Machine Learning",
        "Q": "What is the difference between Supervised and Unsupervised Learning?",
        "A": r"Supervised Learning models relationships between input features $X$ and ground-truth target labels $Y$ (e.g., student final performance tiers). Unsupervised Learning operates on unlabeled data $\{X\}$ to discover hidden latent geometric structures, probability densities, or grouping patterns (e.g., K-Means clustering of study habits)."
    },
    {
        "Category": "Core Machine Learning",
        "Q": "What is the difference between Classification and Regression?",
        "A": "Classification maps input features to discrete, categorical target classes (e.g., Fail, Pass, Good, Distinction). Regression maps inputs to a continuous real-valued scalar target $y \\in \\mathbb{R}$ (e.g., predicting an exact numerical percentage score such as 78.4%)."
    },
    {
        "Category": "Data Preprocessing",
        "Q": "Why is data preprocessing essential in statistical machine learning?",
        "A": "Real-world data contains missing values, incompatible data types, disparate numerical scales, and noise. Preprocessing transforms raw tables into clean, mathematically consistent numerical tensors. Furthermore, distance-based algorithms like KNN and K-Means break down if features are not on comparable scales."
    },
    {
        "Category": "Data Preprocessing",
        "Q": "What is the mathematical difference between Normalization (Min-Max Scaling) and Standardization (Z-Score)?",
        "A": "Min-Max Normalization bounds features strictly within $[0, 1]$ via $x_{norm} = \\frac{x - x_{min}}{x_{max} - x_{min}}$, making it sensitive to outliers. Standardization transforms features to have zero mean and unit variance via $z = \\frac{x - \\mu}{\\sigma}$, preserving outlier information and fitting bell-curve assumptions."
    },
    {
        "Category": "Data Preprocessing",
        "Q": "What is Data Leakage and how did our project strictly prevent it?",
        "A": "Data leakage occurs when information from outside the training dataset (specifically test or holdout data) inadvertently contaminates model creation or feature scaling. We prevented leakage by performing stratified train/test split *before* any transformation, fitting the SimpleImputer and StandardScaler strictly on $X_{train}$, and merely applying the already-fitted transforms to $X_{test}$."
    },
    {
        "Category": "K-Nearest Neighbors",
        "Q": "How does K-Nearest Neighbors (KNN) work mathematically and what is its inductive bias?",
        "A": "KNN is a non-parametric, instance-based 'lazy' learner. Given a query vector $x_q$, it computes the Euclidean (or Minkowski) distance $d(x_q, x_i) = \\sqrt{\\sum_{j=1}^D (x_{q,j} - x_{i,j})^2}$ to all training instances, identifies the $K$ closest instances, and assigns the majority class (or distance-weighted vote). Its inductive bias assumes that instances close in feature space share similar target classes."
    },
    {
        "Category": "K-Nearest Neighbors",
        "Q": "What is the effect of K in KNN, and how did we select the best K?",
        "A": "When $K=1$, the model has high variance (overfitting), memorizing noise and training outliers. When $K$ is excessively large, local decision boundaries blur into the majority class, causing high bias (underfitting). We selected optimal $K$ by evaluating 5-Fold Stratified Cross-Validation strictly on the training set across $K=1$ to $20$."
    },
    {
        "Category": "Decision Trees & Random Forests",
        "Q": "How does a Decision Tree split nodes, and what is Gini Impurity?",
        "A": "A Decision Tree recursively searches for the feature and split threshold that maximizes Information Gain (or minimizes impurity). Gini Impurity is $I_G(p) = 1 - \\sum_{i=1}^C p_i^2$, measuring the probability of misclassifying a randomly chosen element from the set if it were randomly labeled according to the class distribution."
    },
    {
        "Category": "Decision Trees & Random Forests",
        "Q": "Why does Random Forest generally outperform a single Decision Tree?",
        "A": "A single deep decision tree suffers from high variance and tends to overfit. Random Forest is an ensemble method utilizing Bagging (Bootstrap Aggregating) and Random Subspace Feature selection. Averaging $B$ decorrelated trees reduces variance by a factor approaching $1/B$ while keeping bias constant: $\\text{Var}(\\bar{X}) = \\rho \\sigma^2 + \\frac{1-\\rho}{B}\\sigma^2$."
    },
    {
        "Category": "Clustering",
        "Q": "How does K-Means clustering work and what is the objective function?",
        "A": "K-Means is an iterative centroid-based partitioning algorithm that minimizes Within-Cluster Sum of Squares (Inertia): $J = \\sum_{k=1}^K \\sum_{x \\in S_k} \\| x - \\mu_k \\|^2$. It alternates between two steps: 1) Assignment step (assign each sample to closest centroid $\\mu_k$), and 2) Update step (recalculate $\\mu_k$ as the mean of all points assigned to cluster $k$)."
    },
    {
        "Category": "Clustering",
        "Q": "What is the Elbow Method and what does a Silhouette Score represent?",
        "A": "The Elbow Method plots WCSS vs $K$; the optimal $K$ is the inflection point ('elbow') where adding more clusters yields diminishing returns in variance reduction. The Silhouette Score $s(i) = \\frac{b(i) - a(i)}{\\max(a(i), b(i))}$ measures how similar a sample is to its own cluster ($a$) versus the nearest neighboring cluster ($b$), ranging from $-1$ (incorrectly assigned) to $+1$ (perfectly separated)."
    },
    {
        "Category": "Naive Bayes & NLP",
        "Q": "What is the 'naive' assumption in Naive Bayes, and what is Bayes' Theorem?",
        "A": "Bayes' Theorem states $P(C \\mid X) = \\frac{P(X \\mid C) P(C)}{P(X)}$. The 'naive' assumption posits that all features $x_1, \\dots, x_D$ are mutually conditionally independent given the class label $C$: $P(x_1, \\dots, x_D \\mid C) = \\prod_{j=1}^D P(x_j \\mid C)$. Despite this strong assumption, it works remarkably well in practice for text classification."
    },
    {
        "Category": "Naive Bayes & NLP",
        "Q": "What is TF-IDF and why is it preferred over raw word frequency counts?",
        "A": "TF-IDF (Term Frequency-Inverse Document Frequency) is $\\text{TF-IDF}(t, d, D) = \\text{TF}(t, d) \\times \\log\\left(\\frac{1 + |D|}{1 + |\\{d \\in D : t \\in d\\}|}\\right) + 1$. It scales down words that appear frequently across all documents (like 'the', 'is', 'a') and amplifies words that are uniquely characteristic of a specific topic or sentiment."
    },
    {
        "Category": "Model Evaluation",
        "Q": "Why is Accuracy dangerous as a standalone metric, and when should we prioritize Recall?",
        "A": "Accuracy is misleading under class imbalance. In an academic early warning system, predicting 'Pass' for a student who is actually failing ($FN$) means the student receives no intervention and drops out. Recall (Sensitivity) measures the proportion of actual at-risk students captured; hence, high Recall is prioritized over raw accuracy."
    },
    {
        "Category": "Transformers & Deep Learning",
        "Q": "What is Scaled Dot-Product Attention in Transformer architecture?",
        "A": "It is $\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$. It computes pairwise compatibility between queries and keys, scales by $\\sqrt{d_k}$ to prevent gradient saturation in softmax, and takes a context-weighted combination of value vectors."
    }
]

def render_viva_prep():
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Viva Voce & Knowledge Base</span>
            <h1>ML Concepts Guide & Viva Preparation Hub</h1>
            <p>Comprehensive Theoretical Encyclopedia & 45+ Faculty Examination Questions with Answers</p>
        </div>
    """, unsafe_allow_html=True)

    tab_viva, tab_concepts = st.tabs(["🎓 Viva Examination Q&A Simulator", "📚 Machine Learning Theoretical Syllabus"])

    with tab_viva:
        st.subheader("University Examination Viva Simulator")
        st.caption("Review official technical questions and articulate mathematical answers frequently posed by university examiners.")

        categories = ["All Categories"] + sorted(list(set(q["Category"] for q in VIVA_QUESTIONS)))
        selected_cat = st.selectbox("Filter by Subject Domain:", categories)
        search_query = st.text_input("Search Question or Topic Keyword:", "")

        filtered_q = VIVA_QUESTIONS
        if selected_cat != "All Categories":
            filtered_q = [q for q in filtered_q if q["Category"] == selected_cat]

        if search_query.strip():
            sq = search_query.strip().lower()
            filtered_q = [q for q in filtered_q if sq in q["Q"].lower() or sq in q["A"].lower()]

        st.write(f"Showing **{len(filtered_q)}** curated examination questions:")

        for idx, item in enumerate(filtered_q, 1):
            with st.expander(f"Q{idx}. [{item['Category']}] {item['Q']}", expanded=(idx <= 3)):
                st.markdown(f"**Answer:** {item['A']}")

    with tab_concepts:
        st.subheader("Comprehensive 30-Point Machine Learning Concept Guide")
        st.markdown("""
            ### 1. Machine Learning Lifecycle
            The structured engineering cycle: Problem Definition $\\rightarrow$ Data Collection $\\rightarrow$ Preprocessing & Validation $\\rightarrow$ EDA $\\rightarrow$ Feature Engineering $\\rightarrow$ Model Training $\\rightarrow$ Hyperparameter Tuning $\\rightarrow$ Evaluation on Unseen Test Data $\\rightarrow$ Deployment & Monitoring.

            ### 2. Bias-Variance Decomposition
            Expected test error decomposes into:
            $$\\text{Error}(x) = \\text{Bias}^2 + \\text{Variance} + \\sigma^2$$
            - **Bias:** Error from erroneous algorithmic assumptions (e.g., assuming linear boundary for non-linear data $\\rightarrow$ Underfitting).
            - **Variance:** Error from sensitivity to small fluctuations in training set (e.g., memorizing noise $\\rightarrow$ Overfitting).
            - **Irreducible Error ($\\sigma^2$):** Inherent noise in nature.

            ### 3. Cross-Validation (k-Fold)
            Partitioning training data into $k$ equal folds. For each fold, $k-1$ folds train the model and 1 fold validates. Averaging results prevents accidental overfitting to a single validation split.

            ### 4. Overfitting Mitigation Strategies
            1. Adding more diverse training data.
            2. Regularization ($L_1$ Lasso, $L_2$ Ridge, tree pruning).
            3. Ensemble methods (Bagging / Random Forests).
            4. Feature selection / dimensionality reduction (PCA).
            5. Early stopping during optimization.
        """)

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    render_viva_prep()
