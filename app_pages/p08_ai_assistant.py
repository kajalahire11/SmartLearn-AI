"""
SmartLearn AI - Page 8: AI Study Assistant & Personalized Advisor
"""

import os
import streamlit as st
import pandas as pd

from src.recommendations import get_gemini_study_advice, generate_rule_based_study_plan

def render_ai_assistant(df):
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Module 8 · Intelligent Advisory</span>
            <h1>AI Study Assistant & Pedagogical Advisor</h1>
            <p>Personalized Learning Pathways, Time-Management Engineering & Diagnostic Early Intervention</p>
        </div>
    """, unsafe_allow_html=True)

    has_api_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    if has_api_key:
        st.success("🤖 Google Gemini Generative AI Engine Active (GEMINI_API_KEY detected in environment).")
    else:
        st.info("⚙️ Built-in Heuristic Recommendation Engine Active. (To activate live Google Gemini LLM reasoning, export GEMINI_API_KEY=your_key). The rule-based engine is fully functional.")

    tab_plan, tab_chat = st.tabs(["📅 Automated 7-Day Study Blueprint", "💬 Interactive Academic Advisor"])

    # Fetch last student payload if available or configure sample
    if "last_student_payload" in st.session_state:
        profile = st.session_state["last_student_payload"]
        st.caption("Loaded parameters from your most recent Prediction session.")
    else:
        profile = {
            "attendance_percentage": 72.0,
            "study_hours_per_day": 3.0,
            "previous_exam_score": 58.0,
            "assignment_score": 64.0,
            "internal_marks": 17.0,
            "sleep_hours": 6.0,
            "predicted_category": "Pass"
        }

    with tab_plan:
        st.subheader("Dynamic Student Profile Diagnostic")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Attendance", f"{profile['attendance_percentage']}%")
        c2.metric("Study Hours", f"{profile['study_hours_per_day']} hrs/day")
        c3.metric("Previous Exam", f"{profile['previous_exam_score']}/100")
        c4.metric("Predicted Tier", profile.get('predicted_category', 'Good'))

        st.markdown("---")
        plan = generate_rule_based_study_plan(profile)

        st.subheader("1. Diagnostic & Root Cause Analysis")
        for diag in plan["diagnostics"]:
            st.warning(f"⚠️ {diag}")

        st.subheader("2. Recommended Daily Time Distribution")
        col_t1, col_t2, col_t3 = st.columns(3)
        col_t1.metric("Theory & Concepts", plan["study_split"]["Theory"])
        col_t2.metric("Hands-on Problem Solving", plan["study_split"]["Practice"])
        col_t3.metric("Active Recall & Tests", plan["study_split"]["Revision"])

        st.subheader("3. Structured 7-Day Weekly Timetable")
        schedule_df = pd.DataFrame(plan["weekly_schedule"])
        st.table(schedule_df)

        st.subheader("4. Actionable Habits for Immediate Grade Improvement")
        for act in plan["action_items"]:
            st.write(f"• {act}")

    with tab_chat:
        st.subheader("Query the AI Academic Mentor")
        st.caption("Ask specific pedagogical questions regarding study techniques, exam preparation, or time allocation.")

        sample_prompts = [
            "How can this student improve previous exam score from 58 to 80 in 6 weeks?",
            "What strategies help balance computer programming labs with theoretical exams?",
            "How can a student suffering from sleep deprivation optimize memory retention before finals?",
            "What active recall techniques work best for mastering machine learning algorithms?"
        ]

        selected_prompt = st.selectbox("Select a Sample Query (or write custom question below):", ["-- Select a Query --"] + sample_prompts)
        user_query = st.text_input("Your Question to Academic Mentor:", value="" if selected_prompt == "-- Select a Query --" else selected_prompt)

        if st.button("🚀 Get Tailored Advice", type="primary"):
            if not user_query.strip():
                st.warning("Please type a question.")
            else:
                with st.spinner("Generating pedagogical recommendations..."):
                    advice_res = get_gemini_study_advice(profile, user_question=user_query)

                st.markdown("---")
                st.markdown(f"**Advisor Engine:** `{advice_res.get('source', 'SmartLearn Heuristic')}`")
                
                if "response_text" in advice_res:
                    st.markdown(advice_res["response_text"])
                elif "data" in advice_res:
                    st.info(advice_res.get("message", ""))
                    fb_data = advice_res["data"]
                    st.markdown("### Heuristic Advisor Recommendations:")
                    for d in fb_data["diagnostics"]:
                        st.write(f"- **Diagnosis:** {d}")
                    for a in fb_data["action_items"]:
                        st.write(f"- **Guidance:** {a}")

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from src.preprocessing import load_student_dataset
    df_sample = load_student_dataset()
    render_ai_assistant(df_sample)

