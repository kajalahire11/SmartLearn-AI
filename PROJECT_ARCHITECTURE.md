# SmartLearn AI – Technical Architecture & System Design Document

This document details the architectural topology, data pipelines, module interactions, and software engineering principles of the **SmartLearn AI** platform.

---

## 1. Architectural Topology & Component Overview

SmartLearn AI is designed using a decoupled, layered architectural pattern comprising four core subsystems:
1. **Presentation & Dashboard Layer (Streamlit + Plotly + Custom CSS):** Provides responsive multi-page UI, parameter input controls, and interactive chart rendering.
2. **Business Logic & Machine Learning Engine (`src/`):** Implements data preprocessing, model training, cross-validation, unsupervised clustering, NLP text vectorization, real-time inference, and report compilation.
3. **Model & Artifact Persistence Layer (`models/`):** Stores serialized Scikit-learn estimators, scalers, imputers, encoders, and benchmark metrics using Joblib.
4. **Data Repository Layer (`dataset/`):** Manages primary and secondary datasets in structured CSV format.

```mermaid
graph TD
    subgraph UI_Layer ["Presentation Layer (Streamlit Frontend)"]
        UI_Dash["Overview Dashboard (p01_dashboard.py)"]
        UI_Pred["Prediction Form (p02_predictions.py)"]
        UI_Expl["Data Explorer (p03_data_explorer.py)"]
        UI_EDA["EDA Analytics (p04_eda.py)"]
        UI_Lab["ML Model Lab (p05_model_lab.py)"]
        UI_Clust["Student Clustering (p06_clustering.py)"]
        UI_NLP["Feedback NLP (p07_feedback_nlp.py)"]
        UI_AI["AI Study Assistant (p08_ai_assistant.py)"]
        UI_Rep["Reports & PDF (p09_reports.py)"]
        UI_Sales["Sales Clustering (p10_sales_clustering.py)"]
        UI_News["Fake News Lab (p11_fake_news.py)"]
        UI_Trans["Transformer Lab (p12_transformer_lab.py)"]
    end

    subgraph Core_Engine ["Business Logic & ML Engine (src/)"]
        Prep["preprocessing.py<br>(Imputation, Scaling, Split)"]
        Train["model_training.py<br>(KNN, DT, RF, GNB)"]
        Infer["prediction.py<br>(Inference & Z-Score Attribution)"]
        Clust["clustering.py<br>(K-Means, Silhouette, Dendrogram)"]
        NLP["feedback_classifier.py<br>(TF-IDF & Multinomial NB)"]
        Recs["recommendations.py<br>(Heuristic Planner & Gemini LLM)"]
        RepGen["report_generator.py<br>(ReportLab PDF Engine)"]
    end

    subgraph Persistence ["Persistence & Storage Layer"]
        Models[("models/*.joblib<br>Trained Estimators & Scalers")]
        Data[("dataset/*.csv<br>Student, Feedback, Sales, News")]
    end

    UI_Dash --> Prep
    UI_Pred --> Infer
    UI_Expl --> Prep
    UI_EDA --> Data
    UI_Lab --> Train
    UI_Clust --> Clust
    UI_NLP --> NLP
    UI_AI --> Recs
    UI_Rep --> RepGen
    UI_Sales --> Clust
    UI_News --> NLP
    UI_Trans --> Recs

    Train --> Models
    Train --> Data
    Prep --> Models
    Prep --> Data
    Infer --> Models
    Clust --> Models
    NLP --> Models
    RepGen --> Models
```

---

## 2. End-to-End Data Pipelines

### Pipeline 1: Preprocessing & Leakage-Free Train/Test Split
```mermaid
sequenceDiagram
    autonumber
    participant D as dataset/student_performance.csv
    participant P as src/preprocessing.py
    participant S as StandardScaler & SimpleImputer
    participant T as Stratified Train/Test Split
    participant M as models/*.joblib

    P->>D: Ingest 1,200 records via pd.read_csv()
    P->>P: Validate required columns
    P->>T: Stratified split (80% Train, 20% Test) on target tier
    Note over P,S: NO DATA LEAKAGE: Transformers fit strictly on Train
    P->>S: Fit SimpleImputer(median) on X_train
    P->>S: Fit StandardScaler on X_train
    S->>M: Serialize fitted scalers to models/
    P->>S: Transform X_test using pre-fitted parameters
    P-->>Train: Return X_train_scaled, X_test_scaled, y_train, y_test
```

### Pipeline 2: Real-Time Inference & Feature Attribution
```mermaid
sequenceDiagram
    autonumber
    participant User as Student/Faculty User
    participant Form as p02_predictions.py
    participant Engine as src/prediction.py
    participant Scaler as models/standard_scaler.joblib
    participant Model as models/rf_model.joblib
    participant Rep as src/report_generator.py

    User->>Form: Submit academic metrics (Attendance, Study Hours, Scores)
    Form->>Engine: Send single student feature dictionary
    Engine->>Scaler: Transform features with pre-fitted scaler
    Engine->>Model: Query model.predict() & model.predict_proba()
    Model-->>Engine: Class index + Posterior probabilities
    Engine->>Engine: Calculate Z-score deviations from cohort means
    Engine->>Engine: Evaluate Early Warning Intervention rules
    Engine-->>Form: Return tier, confidence %, feature attribution & advice
    Form->>Rep: (Optional) Request official diagnostic PDF
    Rep-->>User: Download print-ready ReportLab PDF
```

---

## 3. Module Responsibility Matrix

| Module Name | File Path | Inputs | Key Processing | Outputs | Dependencies |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Data Generator** | `src/data_generator.py` | Random seed, record counts | Synthesizes correlated academic, feedback, sales, and fake news records | 4 CSV files in `dataset/` | NumPy, Pandas |
| **Preprocessing** | `src/preprocessing.py` | Raw DataFrame, scaler type | Validation, median imputation, Z-score/Min-Max scaling, stratified splitting | `X_train`, `X_test`, `y_train`, `y_test`, serialized scalers | Scikit-learn, Joblib |
| **Model Training** | `src/model_training.py` | Training & testing splits | Fits KNN (CV $K$-tuning), Decision Tree, Random Forest, Gaussian NB; measures latency and metrics | Trained models in `models/`, comparison tables | Scikit-learn, NumPy |
| **Prediction Engine**| `src/prediction.py` | Student feature dict or batch CSV | Loads model & scaler; executes inference; computes Z-score feature attributions | Prediction tier, confidence, probabilities, action recommendations | Scikit-learn, Pandas |
| **Clustering Engine**| `src/clustering.py` | Scaled continuous feature matrix | K-Means ($K=2..8$), Elbow WCSS, Silhouette scores, 2D/3D PCA, Ward dendrograms | Clustered DataFrame, centroid profiles, linkage matrix | Scikit-learn, SciPy |
| **NLP Classifier** | `src/feedback_classifier.py`| Raw text corpus, user query text | Regex cleaning, TF-IDF n-gram extraction, Laplace Multinomial Naive Bayes | Class label, confidence %, sentiment distributions | Scikit-learn, Regex |
| **AI Advisor** | `src/recommendations.py`| Student performance metrics | Weak-area diagnostic, 7-day study schedule generation, Google Gemini LLM API | Weekly timetable, study split, LLM study guide | Google GenAI SDK |
| **Report Generator**| `src/report_generator.py`| Student diagnostic data, benchmark table | Formats typography, layout, tables, and color styles in PDF buffer | Binary PDF document bytes | ReportLab |

---

## 4. Software Design & Quality Principles

1. **Decoupled Architecture:** Business logic and mathematical modeling reside entirely in `src/`. Streamlit UI components in `pages/` only consume engine functions, ensuring tests can execute headlessly without Streamlit.
2. **Defensive Input Validation:** Uploaded datasets undergo strict schema validation via `validate_student_data()`. Incomplete datasets are rejected with descriptive error notifications.
3. **Statistically Sound Model Selection:** Hyperparameter tuning (such as selecting $K$ in KNN) uses 5-Fold Stratified Cross-Validation on $X_{train}$. The holdout test set ($X_{test}$) is strictly preserved for final evaluation.
4. **Graceful Degradation & High Availability:** If external Generative AI services (Google Gemini API) are unavailable or unconfigured, the application falls back immediately to its internal deterministic heuristic recommendation engine without application crash or degradation.
5. **Persistent Artifact Serialization:** All fitted pipelines, scalers, and models are serialized using `joblib`, enabling sub-millisecond inference latencies on production servers without retraining delays.

