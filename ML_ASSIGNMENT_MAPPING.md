# SmartLearn AI – Machine Learning College Practical Syllabus Mapping

This document provides a strict, one-to-one mapping between the university laboratory syllabus practical assignments and their exact implementation in the **SmartLearn AI** codebase and interactive web application.

---

## Master Mapping Matrix

| Practical Assignment | Syllabus Requirement | Primary Implementation Files | Key Functions & Classes | Interactive Application Page |
| :--- | :--- | :--- | :--- | :--- |
| **Assignment 1** | Create dataset, store CSV and load using Pandas. | `src/data_generator.py`<br>`src/preprocessing.py` | `generate_student_performance_dataset()`<br>`load_student_dataset()` | **Module 3:** Data Explorer & Data Dictionary |
| **Assignment 2** | ML workflow, training/testing split and model evaluation. | `src/preprocessing.py`<br>`src/model_training.py` | `prepare_train_test_data()`<br>`evaluate_classifier()` | **Module 5:** ML Model Laboratory<br>**Module 2:** Student Predictions |
| **Assignment 3** | Missing values, normalization and categorical encoding. | `src/preprocessing.py` | `preprocess_features()`<br>`SimpleImputer`, `StandardScaler`, `MinMaxScaler`, `LabelEncoder` | **Module 3:** Data Explorer & Schema Audit |
| **Assignment 4** | Univariate, bivariate and multivariate EDA using Matplotlib and Seaborn. | `pages/p04_eda.py` | `render_eda()`<br>`sns.kdeplot`, `sns.heatmap`, `sns.boxplot`, `px.histogram`, `px.scatter_3d` | **Module 4:** Exploratory Data Analysis (EDA) |
| **Assignment 5** | KNN classification, different K values and accuracy versus K plot. | `src/model_training.py`<br>`pages/p05_model_lab.py` | `train_knn_with_k_experiment()`<br>`KNeighborsClassifier`, `StratifiedKFold` | **Module 5:** ML Model Lab $\rightarrow$ KNN Tab |
| **Assignment 6** | Decision Tree and Random Forest comparison and feature importance. | `src/model_training.py`<br>`pages/p05_model_lab.py` | `train_decision_tree()`<br>`train_random_forest()`<br>`feature_importances_` | **Module 5:** ML Model Lab $\rightarrow$ Decision Tree vs RF Tab |
| **Assignment 7** | K-Means and/or hierarchical clustering on `sales_data_sample.csv`. | `src/clustering.py`<br>`pages/p10_sales_clustering.py` | `fit_sales_clustering()`<br>`compute_hierarchical_clustering()`<br>`KMeans`, `dendrogram` | **Curriculum Lab:** Assignment 7 – Sales Clustering |
| **Assignment 8** | Naive Bayes classification with precision, recall and F1-score. | `src/model_training.py`<br>`src/feedback_classifier.py` | `train_gaussian_nb()`<br>`GaussianNB`, `classification_report` | **Module 5:** ML Model Lab $\rightarrow$ Naive Bayes Tab<br>**Module 7:** Feedback Sentiment NLP |
| **Assignment 9** | Fake News Detection using text classification and Naive Bayes. | `src/feedback_classifier.py`<br>`pages/p11_fake_news.py` | `train_text_classifier()`<br>`predict_text()`<br>`TfidfVectorizer`, `MultinomialNB` | **Curriculum Lab:** Assignment 9 – Fake News Detection |
| **Assignment 10** | AI content generation using Transformer architecture and modern LLMs. | `src/recommendations.py`<br>`pages/p12_transformer_lab.py` | `generate_ai_educational_content()`<br>`get_gemini_study_advice()`<br>`google-genai` SDK | **Curriculum Lab:** Assignment 10 – Transformer Lab & LLM |

---

## Detailed Assignment Breakdown

### Assignment 1: Create Dataset, Store CSV & Ingest via Pandas
- **Objective:** Create a realistic tabular dataset, serialize to disk in CSV format, and load using Pandas DataFrame structures.
- **Code Location:** `src/data_generator.py` (lines 14–120) and `src/preprocessing.py` (lines 48–60).
- **Dataset Generated:** `dataset/student_performance.csv` (1,200 rows, 15 columns) with realistic statistical distributions (Gaussian study hours, beta attendance, correlated continuous target).
- **Pandas Methods Applied:** `pd.DataFrame()`, `df.to_csv()`, `pd.read_csv()`, `df.describe()`, `df.info()`.
- **UI Demonstration:** Open the **Data Explorer & Schema** page to view live pagination, column dtypes, and summary statistics.

### Assignment 2: Machine Learning Workflow & Train/Test Evaluation
- **Objective:** Establish an end-to-end ML lifecycle: ingestion $\rightarrow$ preprocessing $\rightarrow$ stratified split $\rightarrow$ fitting $\rightarrow$ multi-metric evaluation.
- **Code Location:** `src/preprocessing.py` (`prepare_train_test_data()`) and `src/model_training.py` (`evaluate_classifier()`).
- **No Data Leakage Guarantee:** `StandardScaler` and `SimpleImputer` are fitted exclusively on the 80% training fold ($X_{train}$), and applied as inference transforms on $X_{test}$.
- **Metrics Evaluated:** Accuracy, Macro/Weighted Precision, Macro/Weighted Recall, Macro/Weighted F1-Score, Confusion Matrix, and Training Time in milliseconds.
- **UI Demonstration:** Open **ML Model Laboratory** $\rightarrow$ Model Comparison Benchmark table.

### Assignment 3: Missing Values, Normalization & Categorical Encoding
- **Objective:** Implement data cleaning and feature engineering pipelines.
- **Code Location:** `src/preprocessing.py` (`preprocess_features()`).
- **Methods:**
  - Missing Values: `SimpleImputer(strategy="median")` for continuous features; mode imputation for categoricals.
  - Scaling: `StandardScaler` ($z = \frac{x - \mu}{\sigma}$) and `MinMaxScaler` ($x' = \frac{x - min}{max - min}$).
  - Categorical Encoding: `LabelEncoder` for ordinal features and discrete demographics.
- **UI Demonstration:** Data Explorer $\rightarrow$ Feature Missing Value & Type Audit.

### Assignment 4: Exploratory Data Analysis (EDA) with Seaborn & Matplotlib
- **Objective:** Perform univariate, bivariate, and multivariate graphical analysis using classical scientific libraries.
- **Code Location:** `pages/p04_eda.py` (`render_eda()`).
- **Visualizations Implemented:**
  - Univariate: Histograms with marginal boxplots, ECDF curves.
  - Bivariate: OLS regression scatter plots, `sns.kdeplot()` bivariate density contours, multi-panel `sns.boxplot()`.
  - Multivariate: Full Pearson correlation heatmap (`sns.heatmap()`), 3D scatter plots.
- **UI Demonstration:** Open **Exploratory Data Analysis (EDA)** $\rightarrow$ Seaborn & Matplotlib Lab tab.

### Assignment 5: KNN Classification & Accuracy vs K Curve
- **Objective:** Train K-Nearest Neighbors classifier, test $K \in [1, 20]$, evaluate performance, and plot Accuracy vs $K$.
- **Code Location:** `src/model_training.py` (`train_knn_with_k_experiment()`).
- **Optimization Strategy:** 5-Fold Stratified Cross-Validation strictly inside the training set selects the optimal $K$, avoiding test set snooping.
- **UI Demonstration:** ML Model Laboratory $\rightarrow$ **KNN & Accuracy vs K Curve** tab. Interactive Plotly chart illustrates the bias-variance tradeoff across $K=1..20$.

### Assignment 6: Decision Tree vs Random Forest Comparison
- **Objective:** Train single decision tree and ensemble random forest, extract feature importances, and explain bagging.
- **Code Location:** `src/model_training.py` (`train_decision_tree()`, `train_random_forest()`).
- **Features Extracted:** Tree depth, leaf count, Gini importance ranking for all 11 features.
- **Mathematical Justification:** Variance reduction via ensemble averaging $\text{Var}(\bar{X}) = \rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$.
- **UI Demonstration:** ML Model Laboratory $\rightarrow$ **Decision Tree vs Random Forest** tab.

### Assignment 7: K-Means & Hierarchical Clustering on `sales_data_sample.csv`
- **Objective:** Unsupervised clustering and dendrogram generation on commercial retail sales dataset.
- **Code Location:** `src/clustering.py` (`fit_sales_clustering()`, `compute_hierarchical_clustering()`) and `pages/p10_sales_clustering.py`.
- **Dataset Used:** `dataset/sales_data_sample.csv` (600 transactions, attributes: `QUANTITYORDERED`, `PRICEEACH`, `SALES`, `MSRP`).
- **Algorithms:**
  - K-Means with Elbow Curve (WCSS/Inertia) and Silhouette Scores for $K=2..6$.
  - Agglomerative Hierarchical Clustering with Ward linkage and Euclidean distance metric.
- **UI Demonstration:** Curriculum Section $\rightarrow$ **Assignment 7: Sales Clustering Lab**.

### Assignment 8: Naive Bayes Classification (Precision, Recall, F1)
- **Objective:** Formulate Bayes' Theorem classification with precision, recall, and F1-score evaluation.
- **Code Location:** `src/model_training.py` (`train_gaussian_nb()`) and `src/feedback_classifier.py` (`train_text_classifier()`).
- **Implementations:**
  - Continuous Features: `GaussianNB` on student performance features.
  - Text Features: `MultinomialNB` with Laplace smoothing ($\alpha = 1.0$) on student qualitative feedback.
- **UI Demonstration:** ML Model Laboratory $\rightarrow$ Naive Bayes Tab & Feedback Sentiment Analysis page.

### Assignment 9: Fake News Detection via Text Classification
- **Objective:** NLP classification system to detect fabricated vs authentic news articles using Naive Bayes.
- **Code Location:** `src/feedback_classifier.py` and `pages/p11_fake_news.py`.
- **Dataset Used:** `dataset/fake_news_sample.csv` (350 labeled articles: title, text, category, label).
- **Pipeline:** Regex text cleaning $\rightarrow$ TF-IDF Vectorization ($n$-grams 1 to 2) $\rightarrow$ Multinomial Naive Bayes.
- **UI Demonstration:** Curriculum Section $\rightarrow$ **Assignment 9: Fake News Detection**.

### Assignment 10: Transformer Architecture & AI Content Generation
- **Objective:** Explore Self-Attention mechanics in Transformer architecture and generate educational materials using modern LLMs.
- **Code Location:** `src/recommendations.py` (`generate_ai_educational_content()`) and `pages/p12_transformer_lab.py`.
- **Theoretical Content:** Scaled Dot-Product Attention $\text{softmax}(QK^T/\sqrt{d_k})V$, Multi-Head Attention, Positional Encoding.
- **Generative AI:** Google Gemini 2.5 Flash API integration with transparent offline heuristic study material generator.
- **UI Demonstration:** Curriculum Section $\rightarrow$ **Assignment 10: Transformer Architecture & LLMs**.

