# SmartLearn AI – Setup, Execution & Troubleshooting Guide

This guide provides step-by-step instructions for installing, configuring, running, testing, and debugging the **SmartLearn AI** application on Windows, macOS, and Linux systems.

---

## 1. System Requirements & Prerequisites
- **Operating System:** Windows 10/11, macOS (Apple Silicon or Intel), or Linux (Ubuntu 20.04+).
- **Python Version:** Python 3.11, 3.12, or 3.14 (64-bit recommended).
- **Memory (RAM):** Minimum 4 GB RAM (8 GB recommended).
- **Disk Space:** Approximately 500 MB for Python packages, serialized models, and synthetic datasets.
- **Web Browser:** Google Chrome, Mozilla Firefox, Microsoft Edge, or Safari.

---

## 2. Step-by-Step Installation

### Step 2.1: Open Terminal / Shell
- On **Windows:** Open PowerShell or Command Prompt.
- Navigate to the project root directory:
  ```powershell
  cd c:\Users\kajal\OneDrive\Desktop\SmartLearn-AI
  ```

### Step 2.2: Verify Python Version
Confirm Python is installed and accessible:
```bash
python --version
```
*Expected Output:* `Python 3.11.x` (or `Python 3.12.x` / `Python 3.14.x`).

### Step 2.3: Create and Activate Virtual Environment (Recommended)
Creating an isolated virtual environment prevents library conflicts with system-wide packages:

```bash
# Create virtual environment named 'venv'
python -m venv venv

# Activate on Windows (PowerShell):
venv\Scripts\Activate.ps1

# Activate on Windows (Command Prompt):
venv\Scripts\activate.bat

# Activate on macOS / Linux:
source venv/bin/activate
```

### Step 2.4: Install Python Dependencies
Install all required libraries using the bundled `requirements.txt`:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Dataset Generation & Model Training

SmartLearn AI comes with pre-generated datasets in `dataset/` and trained models in `models/`. However, you can regenerate all datasets and retrain all estimators at any time:

### Step 3.1: Regenerate Synthetic Datasets
```bash
python src/data_generator.py
```
This generates:
- `dataset/student_performance.csv` (1,200 records)
- `dataset/student_feedback.csv` (244 records)
- `dataset/sales_data_sample.csv` (600 records)
- `dataset/fake_news_sample.csv` (350 records)

### Step 3.2: Train All Machine Learning Models
```bash
# Train supervised classifiers (KNN, Decision Tree, Random Forest, Gaussian Naive Bayes)
python -m src.model_training

# Fit K-Means and Hierarchical Clustering models
python -m src.clustering

# Train NLP text classifiers (Student Feedback Sentiment & Fake News Detection)
python -m src.feedback_classifier
```

---

## 4. Environment Variables Configuration (Optional)

SmartLearn AI features an optional Google Gemini LLM integration for the AI Study Assistant and Transformer Content Lab.

1. Copy `.env.example` to `.env`:
   ```bash
   copy .env.example .env   # Windows
   cp .env.example .env     # macOS / Linux
   ```
2. Open `.env` and set your API key:
   ```env
   GEMINI_API_KEY=AIzaSy...your_gemini_api_key_here
   ```
3. Alternatively, export the environment variable directly in your active shell:
   ```powershell
   # Windows PowerShell
   $env:GEMINI_API_KEY="your_api_key_here"

   # Windows Command Prompt
   set GEMINI_API_KEY=your_api_key_here

   # macOS / Linux
   export GEMINI_API_KEY="your_api_key_here"
   ```
*Note: If no API key is provided, SmartLearn AI automatically and seamlessly activates its high-precision rule-based expert recommendation engine.*

---

## 5. Running Automated Tests

Before launching the web application, execute the automated test suite to ensure system integrity:
```bash
python -m pytest -v
```
*Expected Output:*
```
tests/test_clustering.py::test_student_kmeans_clustering PASSED
tests/test_clustering.py::test_sales_clustering_assignment_7 PASSED
tests/test_models.py::test_knn_training_and_k_curve PASSED
tests/test_models.py::test_decision_tree_feature_importances PASSED
tests/test_models.py::test_random_forest_training PASSED
tests/test_models.py::test_gaussian_nb_training PASSED
tests/test_nlp.py::test_clean_text PASSED
tests/test_nlp.py::test_feedback_inference PASSED
tests/test_nlp.py::test_fake_news_inference PASSED
tests/test_predictions.py::test_single_student_prediction PASSED
tests/test_predictions.py::test_compare_all_models PASSED
tests/test_predictions.py::test_batch_prediction PASSED
tests/test_preprocessing.py::test_load_dataset PASSED
tests/test_preprocessing.py::test_validation_logic PASSED
tests/test_preprocessing.py::test_preprocessing_and_leakage_prevention PASSED

============================= 15 passed in ~17s =============================
```

---

## 6. Launching the Web Application

Launch the Streamlit web server:
```bash
python -m streamlit run app.py
```
Or directly:
```bash
streamlit run app.py
```

### Accessing the Web Application
Once launched, the terminal displays the local network URL:
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```
Open your preferred web browser and navigate to **`http://localhost:8501`**.

---

## 7. Troubleshooting & FAQ

### Issue 1: `ModuleNotFoundError: No module named 'src'`
- **Cause:** Running sub-scripts directly without package context.
- **Solution:** Always run using `python -m src.<module_name>` or run the main app using `streamlit run app.py`. All `src/` modules also contain dynamic `sys.path` injection as a failsafe.

### Issue 2: `Port 8501 is already in use`
- **Cause:** Another Streamlit process is occupying the default port.
- **Solution:** Run on a different port:
  ```bash
  python -m streamlit run app.py --server.port 8502
  ```

### Issue 3: `streamlit : The term 'streamlit' is not recognized`
- **Cause:** Python Scripts directory is not on the system PATH.
- **Solution:** Use Python module execution format:
  ```bash
  python -m streamlit run app.py
  ```

### Issue 4: `Model file 'rf_model.joblib' not found`
- **Cause:** The serialized models in `models/` were deleted or moved.
- **Solution:** Run `python -m src.model_training` to train and regenerate all model files.

### Issue 5: How to stop the Streamlit server?
- Press `Ctrl + C` in the active terminal window to gracefully terminate the server process.

