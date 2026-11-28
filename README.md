# SmartLearn AI – Intelligent Student Performance Analytics & Prediction System

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Visualizations-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)

> **Understand Performance. Predict Potential. Improve Learning.**

SmartLearn AI is an interactive Machine Learning web application designed to analyze academic patterns, forecast semester performance, and identify students who require early academic support.

---

## 📖 About the Project

SmartLearn AI helps educators and students move beyond retrospective grading by providing proactive, data-driven academic insights. The platform combines supervised predictive modeling, behavioral clustering, and feedback sentiment analysis within an intuitive interface. Its main objective is to demonstrate the practical implementation of the complete machine learning lifecycle—from data preprocessing and exploratory analysis to model benchmarking, unsupervised grouping, and web deployment.

---

## ✨ Key Features

- **Student Performance Prediction:** Predicts student academic performance tiers using trained supervised classification models with multi-model comparison.
- **Interactive Overview Dashboard:** Displays institutional KPIs, performance category distributions, attendance compliance markers, and real-time at-risk student lists.
- **Exploratory Data Analysis (EDA):** Visualizes distributions, correlation matrices, multi-variable boxplots, and scatter charts using Plotly and Seaborn.
- **ML Model Laboratory:** Compares models across key metrics (Accuracy, Precision, Recall, F1-Score) and provides an interactive Accuracy vs. K curve for KNN.
- **Student Clustering & Profiling:** Discovers academic cohorts using K-Means and Hierarchical Clustering with Elbow, Silhouette, and 2D/3D PCA visualizations.
- **Feedback Sentiment Analysis:** Classifies qualitative course feedback into Positive, Neutral, or Negative sentiment using TF-IDF and Naive Bayes.
- **AI Study Assistant:** Generates personalized weekly study recommendations and diagnostic guidance based on identified learning gaps.
- **Retail Sales Clustering:** Unsupervised customer transaction segmentation on commercial order data.
- **Fake News Classification:** Binary text classifier detecting news authenticity using TF-IDF feature weighting.
- **Transformer Architecture Lab:** Educational module demonstrating Scaled Dot-Product Attention, Multi-Head Attention, and Positional Encodings.
- **Supporting Modules:** Includes a Schema Explorer, automated Report Center, 1-to-1 Syllabus Assignment Mapping, and an interactive Viva Preparation guide.

---

## 🛠️ Tech Stack

- **Core Language:** Python (3.11+)
- **Web Interface:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning & NLP:** Scikit-learn, SciPy, Joblib
- **Data Visualization:** Plotly, Matplotlib, Seaborn
- **PDF Generation:** ReportLab
- **Testing:** Pytest

---

## 🧠 Machine Learning Algorithms

- **K-Nearest Neighbors (KNN):** Distance-based classification with dynamic K-value evaluation ($K=1..20$) to observe bias-variance tradeoffs.
- **Decision Tree Classifier:** Recursive feature partitioning using Gini Impurity with constrained tree depth.
- **Random Forest Classifier:** Bagging ensemble of decision trees trained on random feature subsets for variance reduction.
- **Gaussian Naive Bayes:** Probabilistic classifier modeling continuous features via Gaussian likelihood distributions.
- **Multinomial Naive Bayes:** Text classification paired with TF-IDF vectorization for feedback sentiment and news classification.
- **K-Means Clustering:** Unsupervised partitioning minimizing Within-Cluster Sum of Squares (WCSS), evaluated via Elbow and Silhouette methods.
- **Hierarchical Clustering:** Agglomerative clustering with Ward's minimum variance linkage and dendrogram visualization.
- **Dimensionality Reduction:** Principal Component Analysis (PCA) for 2D and 3D visual cluster projection.

---

## 📊 Datasets

The project uses four persistent CSV datasets with realistic distributions:

| Dataset | Dimensions | Purpose |
| :--- | :---: | :--- |
| `student_performance.csv` | 1,200 rows × 15 cols | Core academic performance prediction, EDA, and clustering *(synthetic)* |
| `student_feedback.csv` | 244 rows × 5 cols | Course feedback sentiment text classification *(curated)* |
| `sales_data_sample.csv` | 600 rows × 13 cols | Commercial transaction clustering and customer segmentation *(sample)* |
| `fake_news_sample.csv` | 350 rows × 5 cols | News authenticity classification and text mining *(sample)* |

---

## ⚡ Installation & Run (Windows)

### 1. Clone the Repository
```bash
git clone https://github.com/Student-kajalahire/SmartLearn-AI.git
cd SmartLearn-AI
```

### 2. Create and Activate a Virtual Environment
```powershell
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Run the Application
```powershell
streamlit run app.py
```
Open your browser at: **`http://localhost:8501`**

*(Optional) Run the automated test suite:*
```powershell
pytest
```

---

## 📁 Project Structure

```
SmartLearn-AI/
├── app.py                     # Main application entry point & page router
├── requirements.txt           # Project dependencies
├── README.md                  # Project overview and setup instructions
├── .env.example               # Optional environment configuration template
├── .gitignore                 # Version control exclusions
│
├── app_pages/                 # 14 Modular application pages
│   ├── p01_dashboard.py       # Overview Dashboard
│   ├── p02_predictions.py     # Student Performance Prediction
│   ├── p03_data_explorer.py   # Data Explorer & Schema Audit
│   ├── p04_eda.py             # Exploratory Data Analysis
│   ├── p05_model_lab.py       # ML Model Laboratory
│   ├── p06_clustering.py      # Student Clustering & Cohort Profiling
│   ├── p07_feedback_nlp.py    # Feedback Sentiment Analysis
│   ├── p08_ai_assistant.py    # AI Study Assistant & Advisor
│   ├── p09_reports.py         # Reports & Export Center
│   ├── p10_sales_clustering.py# Sales Data Clustering Lab
│   ├── p11_fake_news.py       # Fake News Detection
│   ├── p12_transformer_lab.py # Transformer Architecture Lab
│   ├── p13_syllabus_mapping.py# Syllabus Assignment Mapping
│   └── p14_viva_prep.py       # Viva Preparation Guide
│
├── dataset/                   # Persistent CSV datasets
│   ├── student_performance.csv
│   ├── student_feedback.csv
│   ├── sales_data_sample.csv
│   └── fake_news_sample.csv
│
├── models/                    # Trained model files and scalers (.joblib)
├── src/                       # Core ML pipelines, preprocessing, and logic
├── assets/                    # Custom CSS styling
└── tests/                     # Automated Pytest suite
```

---

## 👤 Author

**Kajal Ahire**  
GitHub: [@Student-kajalahire](https://github.com/Student-kajalahire)
