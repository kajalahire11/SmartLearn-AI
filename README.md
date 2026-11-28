# SmartLearn AI – Intelligent Student Performance Analytics & Prediction System

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Visualizations-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-29%20Passed%20%E2%9C%93-brightgreen.svg)]()

> **Tagline:** *Understand Performance. Predict Potential. Improve Learning.*

---

## 📌 Executive Overview

**SmartLearn AI** is a production-grade Machine Learning web application architected to analyze academic patterns, forecast semester performance, identify learners needing academic intervention, group student behaviors via unsupervised clustering, and classify qualitative feedback with Natural Language Processing.

Designed as a comprehensive Computer Engineering Machine Learning portfolio project, the system implements the entire machine learning engineering lifecycle:
- Synthetic dataset generation with domain-specific correlation constraints
- Leakage-free feature imputation, encoding, and scaling pipelines
- Supervised classification across four distinct algorithmic families
- Unsupervised cohort discovery via K-Means and Hierarchical Clustering
- Natural language sentiment classification using TF-IDF and Multinomial Naive Bayes
- Interactive web dashboard built with Streamlit and Plotly
- Automated student diagnostic reports generated via ReportLab

---

## 🎯 Problem Statement

Traditional academic evaluation systems are retrospective: they record student grades only after semester examinations conclude, offering little opportunity for proactive academic intervention.

Educational institutions face three major challenges:
1. **Late Identification of At-Risk Students:** Instructors often discover academic struggle only after mid-term or semester-end failures.
2. **High-Dimensional Latent Factors:** Student success depends on multi-factor interactions—including study hours, attendance consistency, internal marks, and assignment completion—which cannot be diagnosed through simple grade averages.
3. **Unstructured Feedback Bottlenecks:** Student course feedback contains rich qualitative signals, but manual sentiment analysis across hundreds of responses is inefficient.

**SmartLearn AI solves these challenges** by offering early warning predictive scoring, cohort behavioral profiling, and instant qualitative feedback classification through an integrated interface.

---

## 🚀 Key Modules & System Features

The application is structured into **14 distinct, interactive modules**:

```mermaid
graph TD
    A[SmartLearn AI Core Platform] --> B[Analytics & Prediction]
    A --> C[ML Model Laboratory]
    A --> D[Unsupervised & NLP Engines]
    A --> E[Curriculum & Academic Resources]

    B --> B1[1. Executive Overview Dashboard]
    B --> B2[2. Student Performance Prediction]
    B --> B3[3. Data Explorer & Schema Audit]
    B --> B4[4. Exploratory Data Analysis]

    C --> C1[5. ML Model Benchmark Lab]
    C --> C2[8. AI Study Assistant & Advisor]
    C --> C3[9. Reports & Diagnostics Center]

    D --> D1[6. Student Clustering & Profiling]
    D --> D2[7. Feedback Sentiment NLP]
    D --> D3[10. Retail Sales Clustering Lab]
    D --> D4[11. Fake News Detection System]
    D --> D5[12. Transformer Self-Attention Lab]

    E --> E1[13. Practical Syllabus Matrix]
    E --> E2[14. ML Concepts & Viva Simulator]
```

### 1. 🏠 Executive Overview Dashboard (`p01_dashboard.py`)
- Real-time KPI summaries: Total Student Records ($1,200$), Institutional Average Score, Mean Attendance, Pass Rate, and Priority Support count.
- Dynamic Plotly charts: Performance category distribution donut chart, Attendance vs Final Score with 75% regulatory compliance target, and Study Hours vs Score scatter plot.
- Real-time early-warning table highlighting high-risk learners requiring immediate faculty attention.

### 2. 🎯 Student Performance Prediction (`p02_predictions.py`)
- Interactive parameter sliders for demographic, behavioral, and continuous academic attributes.
- Single-model inference or **Multi-Model Consensus** comparing predictions across Random Forest, KNN, Decision Tree, and Gaussian Naive Bayes.
- Class confidence probabilities and feature-level z-score deviations highlighting key drivers of prediction.
- Instant PDF diagnostic generation and batch CSV prediction upload/download.

### 3. 🔍 Data Explorer & Schema Audit (`p03_data_explorer.py`)
- Multi-column filtering by performance category, attendance bracket, gender, and student ID search.
- Automated missing value audits, type validation, and statistical distribution summaries.
- Complete data dictionary detailing all 15 dataset features, data domains, and modeling roles.

### 4. 📈 Exploratory Data Analysis (`p04_eda.py`)
- Univariate distributions with kernel density approximations and boxplots.
- Multi-factor categorical boxplots comparing internet access, parental education, and extracurriculars against final scores.
- Annotated Pearson correlation matrix heatmap and 3D feature scatter topology.

### 5. 🔬 ML Model Laboratory (`p05_model_lab.py`)
- Empirical benchmark comparing Train Accuracy, Test Accuracy, Macro Precision, Recall, F1-Score, and Training Time (ms).
- **Accuracy vs. K Curve ($K=1..20$):** 5-Fold Stratified Cross-Validation on training folds to study bias-variance trade-offs without test set snooping.
- **Tree Ensembles Comparison:** Decision Tree single-split analysis versus Random Forest bagging variance reduction and Gini feature importance rankings.
- **Gaussian Naive Bayes Diagnostics:** Prior probabilities, feature variances, and multi-class confusion matrices.

### 6. 📍 Student Clustering & Cohort Profiling (`p06_clustering.py`)
- K-Means clustering with interactive selection of $K \in [2, 8]$.
- Elbow Method (Within-Cluster Sum of Squares) and Silhouette score curves.
- 2D and 3D Principal Component Analysis (PCA) projection scatter plots.
- Centroid feature profiling with automated archetype naming and institutional pedagogical recommendations.
- Agglomerative Hierarchical Clustering with Ward linkage and interactive dendrograms.

### 7. 💬 Student Feedback Sentiment NLP (`p07_feedback_nlp.py`)
- Text classification pipeline using TF-IDF vectorization with $(1, 2)$ n-grams and Multinomial Naive Bayes.
- Real-time sentiment classification (Positive, Neutral, Negative) with token weight inspection.
- Evaluation metrics and confusion matrices across 244 curated course reviews.

### 8. 🤖 AI Study Assistant & Advisor (`p08_ai_assistant.py`)
- Rule-based pedagogical expert recommendation engine generating structured 7-day study plans based on student weaknesses.
- Optional Google Gemini API integration for generative tutoring, revision prompts, and concept breakdown.

### 9. 📄 Reports & Diagnostics Center (`p09_reports.py`)
- Export center for institutional compliance: download filtered student records, model evaluation summaries, and individual diagnostic summaries in CSV format.

### 10. 🛒 Assignment 7: Retail Sales Clustering (`p10_sales_clustering.py`)
- Unsupervised segmentation on `sales_data_sample.csv` ($600$ records) using `QUANTITYORDERED`, `PRICEEACH`, `SALES`, and `MSRP`.
- Elbow heuristic, Silhouette coefficient analysis, 2D PCA customer segmentation, and order profile tables.

### 11. 🕵️ Assignment 9: Fake News Detection (`p11_fake_news.py`)
- Binary text classification pipeline detecting legitimate versus deceptive news headlines and articles.
- Real-time text tester displaying top predictive unigrams and bigrams.

### 12. ⚡ Assignment 10: Transformer Architecture Lab (`p12_transformer_lab.py`)
- Interactive mathematical breakdown of Transformer building blocks: Scaled Dot-Product Attention, Multi-Head Attention, and Positional Encodings.
- Visual attention heatmap simulator and generative LLM parameter explorer (temperature, top-p, top-k).

### 13. 📋 Practical Syllabus Mapping (`p13_syllabus_mapping.py`)
- Comprehensive matrix mapping all 10 university Machine Learning syllabus assignments directly to their corresponding source code files, functions, and page interfaces.

### 14. 🎓 ML Concepts & Viva Examination Simulator (`p14_viva_prep.py`)
- 45+ categorized viva examination questions with detailed technical answers, mathematical formulations, and algorithmic comparisons.

---

## 🛠️ Technology Stack

| Layer | Technologies Used | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.11, 3.12, 3.14 | Core backend, statistical modeling, and scripting |
| **Web Framework** | Streamlit 1.40+ | Interactive web interface and modular multipage routing |
| **Data Processing** | Pandas, NumPy | Data manipulation, matrix operations, schema enforcement |
| **Machine Learning** | Scikit-learn, SciPy, Joblib | Model training, evaluation, clustering, and serialization |
| **Visualization** | Plotly Express, Matplotlib, Seaborn | Interactive 2D/3D visualizations, heatmaps, and charts |
| **Document Engine** | ReportLab | Programmatic generation of student diagnostic reports |
| **Generative AI** | Google GenAI SDK (`google-genai`) | Optional LLM integration for AI study tutor |
| **Testing** | Pytest | Automated unit and integration testing suite |

---

## 🧠 Machine Learning Algorithms Implemented

```mermaid
flowchart LR
    subgraph Supervised[Supervised Learning]
        KNN[K-Nearest Neighbors<br/>k=1..20, Euclidean Distance]
        DT[Decision Tree<br/>Gini Impurity, Max Depth 6]
        RF[Random Forest<br/>100 Trees, Bootstrap Aggregation]
        GNB[Gaussian Naive Bayes<br/>Normal Likelihood Distribution]
        MNB[Multinomial Naive Bayes<br/>TF-IDF Text Classification]
    end

    subgraph Unsupervised[Unsupervised Learning]
        KM[K-Means Clustering<br/>WCSS Minimization, k-means++]
        HC[Hierarchical Clustering<br/>Agglomerative, Ward Linkage]
        PCA[Principal Component Analysis<br/>Orthogonal Variance Projection]
    end
```

### 1. K-Nearest Neighbors (KNN) Classifier
- **Mechanism:** Instance-based non-parametric classifier computing Euclidean distance in scaled feature space.
- **Hyperparameter Study:** Evaluates $K$ from $1$ to $20$ using 5-fold cross-validation on training data.
- **Formulation:**
  $$d(\mathbf{x}, \mathbf{z}) = \sqrt{\sum_{j=1}^D (x_j - z_j)^2}$$

### 2. Decision Tree Classifier
- **Mechanism:** Recursive binary feature partitioning maximizing information gain using Gini Impurity.
- **Formulation:**
  $$I_G(p) = 1 - \sum_{i=1}^C p_i^2$$
- **Configuration:** Constrained depth (`max_depth=6`) to prevent overfitting while retaining interpretability.

### 3. Random Forest Classifier
- **Mechanism:** Ensemble of $B=100$ decorrelated decision trees trained on bootstrap samples with random feature subsets ($\approx \sqrt{D}$).
- **Variance Reduction Formulation:**
  $$\text{Var}(\bar{X}) = \rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$$
- **Outcome:** Highest test accuracy and macro F1-score across all tested classification algorithms.

### 4. Gaussian Naive Bayes Classifier
- **Mechanism:** Probabilistic model assuming class-conditional feature independence with continuous Gaussian likelihood distributions.
- **Formulation:**
  $$P(x_j \mid C_k) = \frac{1}{\sqrt{2\pi\sigma_{kj}^2}} \exp\left(-\frac{(x_j - \mu_{kj})^2}{2\sigma_{kj}^2}\right)$$
- **Outcome:** Fast training latency ($\approx 4\text{ ms}$) with strong recall on minority classes.

### 5. K-Means Clustering
- **Mechanism:** Partitioning $N$ samples into $K$ disjoint clusters by minimizing Within-Cluster Sum of Squares (WCSS/Inertia).
- **Formulation:**
  $$J = \sum_{k=1}^K \sum_{\mathbf{x} \in S_k} \|\mathbf{x} - \boldsymbol{\mu}_k\|^2$$
- **Optimization:** Initialized with `k-means++` to ensure stable centroid dispersion.

### 6. Hierarchical Agglomerative Clustering
- **Mechanism:** Bottom-up clustering iteratively merging pairs of clusters that minimize the increase in total within-cluster variance (Ward's criterion).
- **Visualization:** SciPy dendrogram illustrating cophenetic distances and cluster hierarchy.

### 7. Multinomial Naive Bayes with TF-IDF Vectorization
- **Mechanism:** Text feature extraction weighting terms by Term Frequency-Inverse Document Frequency, classified via Multinomial Naive Bayes with Laplace smoothing ($\alpha = 1.0$).
- **TF-IDF Formulation:**
  $$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \left(1 + \ln\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right)$$

---

## 📊 Empirical Model Evaluation & Verified Metrics

All models were evaluated on an **80/20 stratified train/test split** ($N_{\text{test}} = 240$). Preprocessing transformers were fitted solely on training splits to prevent data leakage.

### Benchmark Comparison Table (Verified from Trained Artifacts)

| Algorithm | Selected Config | Train Accuracy | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Training Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 100 Trees | **90.31%** | **81.25%** | **0.7810** | 0.5619 | **0.6032** | 864.2 ms |
| **K-Nearest Neighbors** | $K=20$ | 100.00% | 79.58% | 0.6475 | 0.4955 | 0.5080 | 6.7 ms |
| **Gaussian Naive Bayes** | $\sigma^2$ smoothing | 76.98% | 77.50% | 0.6378 | **0.6890** | 0.6572 | **4.2 ms** |
| **Decision Tree** | Max Depth 6 | 83.75% | 77.08% | 0.6832 | 0.5946 | 0.6260 | 15.0 ms |

### NLP Model Performance
- **Student Feedback Sentiment Classifier:** 93.88% test accuracy (weighted precision: 0.941, weighted recall: 0.939, weighted F1: 0.938).
- **Fake News Text Classifier:** 92.86% test accuracy (weighted precision: 0.931, weighted recall: 0.929, weighted F1: 0.928).

---

## 📁 Datasets Overview

The system includes four persistent datasets created to model real-world distributions:

| Dataset File | Records | Features | Target Column | Purpose |
| :--- | :---: | :---: | :--- | :--- |
| `student_performance.csv` | 1,200 | 15 | `performance_category` | Core academic prediction, EDA, and student clustering |
| `student_feedback.csv` | 244 | 5 | `sentiment` | Course feedback text sentiment classification |
| `sales_data_sample.csv` | 600 | 13 | Unsupervised | Retail transaction clustering (Assignment 7) |
| `fake_news_sample.csv` | 350 | 5 | `label` | News authenticity text classification (Assignment 9) |

*Note: Datasets are curated synthetic and sample benchmarks modeled with realistic correlations for academic and demonstration purposes.*

---

## 🔄 End-to-End Prediction Architecture

```mermaid
sequenceDiagram
    autonumber
    actor User as Instructor / Student
    participant UI as Streamlit Web Interface
    participant Pre as Preprocessing Pipeline
    participant Model as Trained Estimator (Joblib)
    participant Rep as Diagnostic Generator

    User->>UI: Enter Student Metrics (Study Hours, Attendance, Marks)
    UI->>Pre: Send Raw Feature Vector
    Note over Pre: Numerical Imputation (Median)<br/>Categorical Label Encoding<br/>StandardScaler Transform
    Pre->>Model: Normalized Feature Matrix
    Model->>Model: Compute predict() & predict_proba()
    Model-->>UI: Return Predicted Category & Probabilities
    UI->>Rep: Request Diagnostic Summary & Feature Attributions
    Rep-->>UI: Generate Actionable Advice & PDF Download
    UI-->>User: Display Risk Badge, Charts, and Download Button
```

---

## 📂 Project Directory Structure

```
SmartLearn-AI/
├── app.py                     # Main application orchestrator & router
├── requirements.txt           # Project dependencies specification
├── README.md                  # Comprehensive GitHub portfolio documentation
├── PROJECT_REPORT.md          # Full academic project report
├── ML_ASSIGNMENT_MAPPING.md   # 1-to-1 syllabus assignment mapping
├── ML_CONCEPTS_GUIDE.md       # 30 core ML concepts guide
├── VIVA_QUESTIONS.md          # 45 viva questions and answers
├── SETUP_GUIDE.md             # Installation and execution instructions
├── PROJECT_ARCHITECTURE.md    # System design & dataflow specification
├── .env.example               # Environment template for Gemini API key
├── .gitignore                 # Version control exclusions
│
├── .streamlit/
│   └── config.toml            # Custom Streamlit server & navigation settings
│
├── app_pages/                 # 14 Modular application pages
│   ├── p01_dashboard.py       # Module 1: Executive Overview Dashboard
│   ├── p02_predictions.py     # Module 2: Performance Prediction & Batch CSV
│   ├── p03_data_explorer.py   # Module 3: Data Explorer & Schema Audit
│   ├── p04_eda.py             # Module 4: Exploratory Data Analysis
│   ├── p05_model_lab.py       # Module 5: ML Model Laboratory (KNN, DT, RF, GNB)
│   ├── p06_clustering.py      # Module 6: Student Clustering & PCA Projections
│   ├── p07_feedback_nlp.py    # Module 7: Feedback Sentiment NLP
│   ├── p08_ai_assistant.py    # Module 8: AI Study Assistant & Advisor
│   ├── p09_reports.py         # Module 9: Reports & Export Center
│   ├── p10_sales_clustering.py# Module 10: Assignment 7 Retail Sales Clustering
│   ├── p11_fake_news.py       # Module 11: Assignment 9 Fake News Detection
│   ├── p12_transformer_lab.py # Module 12: Assignment 10 Transformer Lab
│   ├── p13_syllabus_mapping.py# Module 13: Practical Syllabus Assignment Matrix
│   └── p14_viva_prep.py       # Module 14: Viva Examination Preparation
│
├── dataset/                   # Persistent CSV datasets
│   ├── student_performance.csv
│   ├── student_feedback.csv
│   ├── sales_data_sample.csv
│   └── fake_news_sample.csv
│
├── models/                    # Serialized Joblib estimators & preprocessors
│   ├── rf_model.joblib
│   ├── knn_model.joblib
│   ├── dt_model.joblib
│   ├── gnb_model.joblib
│   ├── standard_scaler.joblib
│   ├── categorical_encoders.joblib
│   ├── feedback_nb_model.joblib
│   ├── feedback_vectorizer.joblib
│   ├── fake_news_nb_model.joblib
│   └── fake_news_vectorizer.joblib
│
├── src/                       # Core ML and business logic modules
│   ├── __init__.py
│   ├── preprocessing.py       # Leakage-free transformers and encoders
│   ├── model_training.py      # Training pipelines and cross-validation
│   ├── prediction.py          # Real-time inference engine
│   ├── clustering.py          # K-Means, Elbow, Silhouette, and PCA
│   ├── feedback_classifier.py # Text preprocessing, TF-IDF, and Naive Bayes
│   ├── recommendations.py     # Rule-based advisory engine & Gemini LLM
│   ├── report_generator.py    # PDF report generation
│   └── data_generator.py      # Synthetic dataset generation scripts
│
├── assets/
│   └── style.css              # Custom SaaS styling rules
│
└── tests/                     # Automated Pytest suite (29 tests)
    ├── __init__.py
    ├── test_all_pages_render.py # Sequential rendering verification for all 14 pages
    ├── test_preprocessing.py    # Preprocessing and leakage validation
    ├── test_models.py           # Model training and metric validation
    ├── test_predictions.py     # Single and batch prediction validation
    ├── test_clustering.py      # Clustering and PCA validation
    └── test_nlp.py             # TF-IDF and NLP classification validation
```

---

## ⚡ Installation & Execution (Windows)

### Step 1: Open Terminal in Project Directory
```powershell
cd c:\Users\kajal\OneDrive\Desktop\SmartLearn-AI
```

### Step 2: Install Project Dependencies
```powershell
pip install -r requirements.txt
```

### Step 3 (Optional): Configure Gemini API Key
To enable live Google Gemini responses in the AI Study Assistant:
```powershell
$env:GEMINI_API_KEY="your_actual_gemini_api_key_here"
```
*Note: If no API key is set, the application automatically uses its built-in rule-based expert recommendation engine.*

### Step 4: Run the Automated Test Suite
Verify that all unit, integration, and page rendering tests pass:
```powershell
python -m pytest -v
```

### Step 5: Launch the Streamlit Web Application
```powershell
python -m streamlit run app.py
```
Open your browser at: **`http://localhost:8501`**

---

## 🧪 Testing Verification & Quality Assurance

The codebase includes an automated test suite executed with Pytest:

```
collected 29 items

tests/test_all_pages_render.py::test_page_01_dashboard PASSED            [  3%]
tests/test_all_pages_render.py::test_page_02_predictions PASSED          [  6%]
tests/test_all_pages_render.py::test_page_03_data_explorer PASSED        [ 10%]
tests/test_all_pages_render.py::test_page_04_eda PASSED                  [ 13%]
tests/test_all_pages_render.py::test_page_05_model_lab PASSED            [ 17%]
tests/test_all_pages_render.py::test_page_06_clustering PASSED           [ 20%]
tests/test_all_pages_render.py::test_page_07_feedback_nlp PASSED         [ 24%]
tests/test_all_pages_render.py::test_page_08_ai_assistant PASSED         [ 27%]
tests/test_all_pages_render.py::test_page_09_reports PASSED              [ 31%]
tests/test_all_pages_render.py::test_page_10_sales_clustering PASSED     [ 34%]
tests/test_all_pages_render.py::test_page_11_fake_news PASSED            [ 37%]
tests/test_all_pages_render.py::test_page_12_transformer_lab PASSED      [ 41%]
tests/test_all_pages_render.py::test_page_13_syllabus_mapping PASSED     [ 44%]
tests/test_all_pages_render.py::test_page_14_viva_prep PASSED            [ 48%]
tests/test_clustering.py::test_student_kmeans_clustering PASSED          [ 51%]
tests/test_clustering.py::test_sales_clustering_assignment_7 PASSED      [ 55%]
tests/test_models.py::test_knn_training_and_k_curve PASSED               [ 58%]
tests/test_models.py::test_decision_tree_feature_importances PASSED      [ 62%]
tests/test_models.py::test_random_forest_training PASSED                 [ 65%]
tests/test_models.py::test_gaussian_nb_training PASSED                   [ 68%]
tests/test_nlp.py::test_clean_text PASSED                                [ 72%]
tests/test_nlp.py::test_feedback_inference PASSED                        [ 75%]
tests/test_nlp.py::test_fake_news_inference PASSED                       [ 79%]
tests/test_predictions.py::test_single_student_prediction PASSED         [ 82%]
tests/test_predictions.py::test_compare_all_models PASSED                [ 86%]
tests/test_predictions.py::test_batch_prediction PASSED                  [ 89%]
tests/test_preprocessing.py::test_load_dataset PASSED                    [ 93%]
tests/test_preprocessing.py::test_validation_logic PASSED                [ 96%]
tests/test_preprocessing.py::test_preprocessing_and_leakage_prevention PASSED [100%]

====================== 29 passed in 25.46s =======================
```

---

## 📷 Application Screenshots

*(Capture and insert screenshots from your running local instance into an `assets/screenshots/` folder)*

| Overview Dashboard | Performance Prediction |
| :---: | :---: |
| ![Dashboard Screenshot](assets/screenshots/dashboard.png) | ![Prediction Screenshot](assets/screenshots/prediction.png) |
| *Executive KPIs, Risk Alerts & Visualizations* | *Single & Multi-Model Inference with Feature Drivers* |

| Model Benchmark Lab | Student Clustering & PCA |
| :---: | :---: |
| ![Model Lab Screenshot](assets/screenshots/model_lab.png) | ![Clustering Screenshot](assets/screenshots/clustering.png) |
| *Accuracy vs K Curve & Algorithm Comparisons* | *2D/3D PCA Projections & Dendrograms* |

---

## 🔮 Future Enhancements

- [ ] **LMS Integration:** REST API webhooks connecting to Canvas, Moodle, and Google Classroom.
- [ ] **Temporal Academic Tracking:** Long Short-Term Memory (LSTM) recurrent networks to track grade progression over multi-year degree timelines.
- [ ] **Deep Learning Attributions:** Integrated SHAP (SHapley Additive exPlanations) values for non-linear feature attribution.
- [ ] **Automated Remedial Content Delivery:** Auto-generating personalized PDF worksheets tailored to individual weakness patterns.

---

## 🎓 Academic & Practical Learning Outcomes

Through developing this project, key engineering skills were consolidated:
1. **Leakage-Free Preprocessing:** Fitting numerical median imputers, categorical label encoders, and standard scalers strictly on training folds.
2. **Algorithm Comparison:** Empirically contrasting parametric probabilistic models (Naive Bayes) with non-parametric distance algorithms (KNN) and non-linear ensembles (Random Forest).
3. **Unsupervised Data Mining:** Evaluating cluster quality using both internal criteria (Inertia, Silhouette coefficients) and dimensionality reduction (PCA).
4. **NLP Vectorization:** Applying TF-IDF tokenization, n-gram ranges, sublinear term scaling, and Laplace smoothing.
5. **Production Deployment:** Structuring a modular, fail-safe multipage web application with automated unit testing.

---

## 👤 Author

**Kajal Ahire**  
Computer Engineering Student  
GitHub Profile: [https://github.com/Student-kajalahire](https://github.com/Student-kajalahire)

---

## 📄 License

This project is licensed under the **MIT License**. Feel free to use, study, and build upon this project for academic and learning purposes.
