"""
SmartLearn AI - Recommendations & AI Study Assistant Module
Features:
1. Intelligent Rule-Based Academic Advisory Engine (always functional offline fallback).
2. Optional Google Gemini API integration (via GEMINI_API_KEY environment variable).
3. Assignment 10: Transformer Architecture & Generative AI Content Generation Lab.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def generate_rule_based_study_plan(student_profile):
    """
    Expert heuristic academic advisor.
    Generates a personalized study schedule, weak-area diagnostic, and exam revision plan.
    """
    att = float(student_profile.get("attendance_percentage", 80))
    study_hrs = float(student_profile.get("study_hours_per_day", 4))
    prev_exam = float(student_profile.get("previous_exam_score", 70))
    assign_score = float(student_profile.get("assignment_score", 75))
    internal = float(student_profile.get("internal_marks", 20))
    sleep_hrs = float(student_profile.get("sleep_hours", 7))
    pred_cat = student_profile.get("predicted_category", "Good")

    # Diagnostic
    diagnostics = []
    if prev_exam < 50:
        diagnostics.append("Core conceptual gap detected from previous exam results. Immediate remedial revision of foundational concepts is required.")
    if assign_score < 60:
        diagnostics.append("Assignment scores reflect difficulty in applying theoretical principles to problem sets.")
    if internal < 18:
        diagnostics.append("Continuous assessment scores are suboptimal; practical lab submissions and class quizzes need closer attention.")
    if att < 75:
        diagnostics.append("Attendance is below the standard 75% university prerequisite; missing lectures directly harms concept continuity.")
    if sleep_hrs < 6.0:
        diagnostics.append("Sleep deficit (< 6 hrs/night) impairs synaptic consolidation and cognitive focus during test problem solving.")
    if not diagnostics:
        diagnostics.append("Academic metrics are well-balanced. Student displays solid consistency across exams, assignments, and attendance.")

    # Recommended daily allocation
    if pred_cat == "Fail" or prev_exam < 45:
        daily_target = max(study_hrs + 2.0, 5.0)
        theory_split = "40% Foundation Theory & Textbooks"
        practice_split = "40% Solved Examples & Lab Coding"
        revision_split = "20% Active Recall & Past Papers"
    elif pred_cat == "Pass":
        daily_target = max(study_hrs + 1.0, 4.0)
        theory_split = "30% Theory Review"
        practice_split = "50% Problem Solving & Exercises"
        revision_split = "20% Quizzes & Mock Tests"
    else:
        daily_target = max(study_hrs, 3.5)
        theory_split = "20% Advanced Deep Dives"
        practice_split = "50% Complex Projects & Coding"
        revision_split = "30% Peer Discussion & Mock Exams"

    # Weekly schedule blueprint
    schedule = [
        {"day": "Monday", "focus": "Core Theory & Lecture Review", "duration": f"{daily_target:.1f} hrs", "tasks": "Review class lecture notes; clarify doubts with faculty or course materials."},
        {"day": "Tuesday", "focus": "Practical Problem Sets & Coding Labs", "duration": f"{daily_target:.1f} hrs", "tasks": "Solve 5-8 textbook problems; implement code exercises in Python."},
        {"day": "Wednesday", "focus": "Continuous Assessment & Assignments", "duration": f"{daily_target:.1f} hrs", "tasks": "Complete weekly homework assignment; document algorithmic steps."},
        {"day": "Thursday", "focus": "Weak Topic Deep Dive", "duration": f"{daily_target:.1f} hrs", "tasks": "Focus strictly on lowest-scoring subject modules identified in diagnosis."},
        {"day": "Friday", "focus": "Lab Work & Code Refinement", "duration": f"{daily_target:.1f} hrs", "tasks": "Test and debug machine learning implementations; write clean docstrings."},
        {"day": "Saturday", "focus": "Mock Test & Timed Assessment", "duration": f"{max(daily_target - 1.0, 2.5):.1f} hrs", "tasks": "Simulate 90-minute timed past exam paper; evaluate errors rigorously."},
        {"day": "Sunday", "focus": "Spaced Repetition & Rest", "duration": "2.0 hrs", "tasks": "Light flashcard review; organize study goals for upcoming week; rest."}
    ]

    # Concrete Action Items
    actions = [
        f"Target a minimum of {daily_target:.1f} dedicated self-study hours per day (current: {study_hrs} hrs).",
        "Adopt the Pomodoro Technique: 50 minutes of deep distraction-free focus followed by 10 minutes of active physical rest.",
        "Maintain a dedicated 'Mistake Logbook' to track recurring errors in mathematics, logic, or programming syntax.",
        f"Ensure consistent 7.0-8.0 hours of nightly sleep to optimize working memory (current: {sleep_hrs} hrs).",
        "Form a 2-3 person collaborative study group for weekly concept cross-examination."
    ]

    return {
        "engine": "SmartLearn Heuristic Advisory Engine (Offline Fallback)",
        "diagnostics": diagnostics,
        "daily_target_hours": daily_target,
        "study_split": {
            "Theory": theory_split,
            "Practice": practice_split,
            "Revision": revision_split
        },
        "weekly_schedule": schedule,
        "action_items": actions
    }

def get_gemini_study_advice(student_profile, user_question=None):
    """
    Generative AI Assistant using Google GenAI SDK if GEMINI_API_KEY is configured.
    Falls back gracefully and transparently to rule-based engine if key is absent or on network error.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if not api_key:
        fallback = generate_rule_based_study_plan(student_profile)
        return {
            "status": "fallback",
            "source": "Rule-Based Expert Engine",
            "message": "Note: GEMINI_API_KEY environment variable is not configured. Displaying high-precision rule-based educational recommendations.",
            "data": fallback
        }

    try:
        from google import genai
        client = genai.Client(api_key=api_key)

        prompt = f"""
You are SmartLearn AI, an expert academic advisor and Computer Science university mentor.
A student has the following academic performance profile:
- Attendance: {student_profile.get('attendance_percentage')}%
- Daily Study Hours: {student_profile.get('study_hours_per_day')} hrs
- Previous Exam Score: {student_profile.get('previous_exam_score')}/100
- Assignment Score: {student_profile.get('assignment_score')}/100
- Internal Marks: {student_profile.get('internal_marks')}/30
- Sleep Hours: {student_profile.get('sleep_hours')} hrs
- Predicted Performance Category: {student_profile.get('predicted_category', 'Good')}

Student or Faculty Query: {user_question if user_question else "Provide a detailed pedagogical study plan to maximize academic potential."}

Generate an insightful, empathetic, and actionable study response including:
1. Academic Diagnostic & Weak Zone Analysis
2. Tailored 7-Day Study & Revision Strategy
3. Exam-Taking & Cognitive Focus Techniques
"""
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return {
            "status": "success",
            "source": "Google Gemini 2.5 Flash",
            "response_text": response.text
        }
    except Exception as e:
        fallback = generate_rule_based_study_plan(student_profile)
        return {
            "status": "fallback_error",
            "source": "Rule-Based Expert Engine (API Error Fallback)",
            "message": f"Gemini API call failed ({str(e)}). Showing reliable rule-based study advice.",
            "data": fallback
        }

def generate_ai_educational_content(topic, content_type="Flashcards", level="Undergraduate"):
    """
    Syllabus Assignment 10:
    AI Content Generation using LLMs / Transformer Architecture.
    Generates educational flashcards, revision notes, and quiz questions.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)

            prompt = f"""
You are an expert Machine Learning Professor.
Create comprehensive {content_type} on the topic: '{topic}' at the {level} computer engineering level.
Structure the output cleanly with markdown headings, code snippets where relevant, and clear explanations.
"""
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            return {
                "engine": "Google Gemini 2.5 Flash (Transformer LLM)",
                "content": response.text,
                "is_live_llm": True
            }
        except Exception as e:
            pass

    # Built-in High Quality Educational Fallback for Transformer Lab
    topic_clean = topic.strip().title()
    if content_type == "Flashcards":
        content = f"""### 📚 Machine Learning Flashcards: {topic_clean}

**Card 1: Core Definition**
- **Front:** What is the primary definition and goal of {topic_clean}?
- **Back:** {topic_clean} enables computational models to recognize structural patterns and make data-driven predictions without explicit rule programming.

**Card 2: Mathematical Foundation**
- **Front:** What is the underlying loss function or optimization principle in {topic_clean}?
- **Back:** Minimizing empirical risk $\\min_\\theta \\frac{1}{N}\\sum_{{i=1}}^N \\mathcal{{L}}(y_i, f(x_i; \\theta)) + \\lambda \\Omega(\\theta)$ subject to regularization constraints.

**Card 3: Bias-Variance Trade-Off**
- **Front:** How does model capacity in {topic_clean} influence Underfitting vs. Overfitting?
- **Back:** Low capacity causes high bias (underfitting); overly complex capacity memorizes noise, resulting in high variance (overfitting).

**Card 4: Practical Evaluation**
- **Front:** Which metrics best evaluate {topic_clean} under imbalanced class distributions?
- **Back:** Precision, Recall, Macro F1-Score, and Precision-Recall AUC; Accuracy is misleading when majority classes dominate.
"""
    elif content_type == "Quiz Questions":
        content = f"""### 📝 Concept Mastery Quiz: {topic_clean}

**Question 1 (Conceptual):**
Which fundamental assumption must hold before applying {topic_clean} to raw feature matrices?
- A) Features must follow an identical uniform distribution.
- B) Training and testing data must be independent and identically distributed ($i.i.d.$). *(Correct)*
- C) The target variable must always be binary.
- D) Outliers must never exist in the dataset.
*Explanation: The $i.i.d.$ assumption guarantees statistical generalization from train to test sets.*

**Question 2 (Mathematical):**
In gradient optimization applied to {topic_clean}, what occurs if the learning rate $\\alpha$ is configured too high?
- A) Convergence accelerates monotonically.
- B) The loss function oscillates violently and may diverge to infinity. *(Correct)*
- C) Weights shrink unconditionally to zero.
- D) Gradients vanish completely.

**Question 3 (Engineering Practice):**
Why is data standardization ($z = \\frac{{x - \\mu}}{{\\sigma}}$) critical prior to distance-based algorithms like KNN or K-Means?
- A) It prevents large-magnitude features from dominating distance calculations. *(Correct)*
- B) It converts all non-linear relationships into linear equations.
- C) It guarantees 100% test accuracy.
- D) It removes all missing records.
"""
    else:  # Revision Notes
        content = f"""### 📖 Executive Revision Notes: {topic_clean}

#### 1. Theoretical Essence
{topic_clean} represents a foundational pillar in statistical machine learning. It models relationships between input vectors $X \\in \\mathbb{{R}}^{{N \\times D}}$ and targets $Y$.

#### 2. Architectural Pipeline
1. **Data Ingestion:** Structured CSV ingestion with validation checks.
2. **Feature Engineering:** Imputation of null values, standard scaling, and categorical encoding.
3. **Model Fitting:** Parameter optimization via objective loss minimization.
4. **Validation:** $k$-fold cross-validation preventing information leakage.

#### 3. Key Strengths & Vulnerabilities
- **Strengths:** High interpretability, strong mathematical rigor, and efficient inference on production servers.
- **Vulnerabilities:** Sensitivity to multicollinearity, computational scaling bottlenecks on massive matrices.
"""

    return {
        "engine": "SmartLearn Built-in Transformer Content Engine (Heuristic Mode)",
        "content": content,
        "is_live_llm": False
    }

