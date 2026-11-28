"""
SmartLearn AI - Page 3: Data Explorer & Data Dictionary
Fulfills Machine Learning Syllabus:
- Assignment 1: Ingest, store, and manipulate datasets with Pandas.
- Assignment 3: Missing values, feature datatypes, and data validation.
"""

import streamlit as st
import pandas as pd
import numpy as np

from src.preprocessing import validate_student_data, get_dataset_summary

DATA_DICTIONARY = [
    {"Feature": "student_id", "Type": "Identifier", "Description": "Unique alphanumeric student identification code (e.g., STD1001).", "Role": "Metadata"},
    {"Feature": "age", "Type": "Integer", "Description": "Chronological age of the student in completed years (18 - 25).", "Role": "Feature"},
    {"Feature": "gender", "Type": "Categorical", "Description": "Student gender identity (Male, Female, Other).", "Role": "Feature"},
    {"Feature": "parental_education", "Type": "Categorical", "Description": "Highest educational attainment level of parents.", "Role": "Feature"},
    {"Feature": "internet_access", "Type": "Binary", "Description": "Availability of high-speed internet connection at student domicile.", "Role": "Feature"},
    {"Feature": "extracurricular_participation", "Type": "Categorical", "Description": "Level of involvement in campus clubs, sports, or student chapters.", "Role": "Feature"},
    {"Feature": "study_hours_per_day", "Type": "Continuous", "Description": "Average self-directed study hours per day outside scheduled classes.", "Role": "Feature"},
    {"Feature": "attendance_percentage", "Type": "Continuous", "Description": "Percentage of lectures and laboratory sessions attended (40.0 - 100.0%).", "Role": "Feature"},
    {"Feature": "sleep_hours", "Type": "Continuous", "Description": "Average nightly sleep duration in hours (3.0 - 10.0).", "Role": "Feature"},
    {"Feature": "previous_exam_score", "Type": "Continuous", "Description": "Cumulative percentage score achieved in previous semester exams.", "Role": "Feature"},
    {"Feature": "assignment_score", "Type": "Continuous", "Description": "Aggregate grade achieved across continuous problem set assignments.", "Role": "Feature"},
    {"Feature": "internal_marks", "Type": "Continuous", "Description": "Continuous internal assessment marks out of 30 standard scale.", "Role": "Feature"},
    {"Feature": "final_exam_score", "Type": "Continuous", "Description": "Final semester exam percentage score (20.0 - 100.0%).", "Role": "Continuous Target"},
    {"Feature": "performance_category", "Type": "Categorical", "Description": "Academic tier: Fail (<50), Pass (50-64), Good (65-79), Distinction (>=80).", "Role": "Classification Target"},
    {"Feature": "support_needed", "Type": "Binary", "Description": "Early intervention indicator: 'Yes' if at-risk or low attendance, else 'No'.", "Role": "Intervention Target"}
]

def render_data_explorer(df):
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Module 3 · Assignment 1 & 3 Focus</span>
            <h1>Data Explorer & Data Dictionary</h1>
            <p>Comprehensive Dataset Inspection, Structural Analysis, Quality Audits & Schema Mapping</p>
        </div>
    """, unsafe_allow_html=True)

    tab_inspect, tab_dict, tab_upload = st.tabs(["🔍 Dataset Inspection", "📖 Data Dictionary", "📤 Custom Dataset Uploader"])

    with tab_inspect:
        summary = get_dataset_summary(df)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows", f"{summary['num_rows']:,}")
        c2.metric("Total Features", summary['num_cols'])
        c3.metric("Missing Values", sum(summary['missing_values'].values()))
        c4.metric("Duplicate Rows", summary['duplicate_rows'])

        st.markdown("---")
        st.subheader("Filter & Explore Records")

        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            sel_cat = st.multiselect(
                "Filter Performance Tier:",
                options=sorted(df["performance_category"].unique()),
                default=sorted(df["performance_category"].unique())
            )
        with f_col2:
            min_att, max_att = st.slider(
                "Attendance Range (%):",
                float(df["attendance_percentage"].min()),
                float(df["attendance_percentage"].max()),
                (float(df["attendance_percentage"].min()), float(df["attendance_percentage"].max()))
            )
        with f_col3:
            sel_gender = st.multiselect(
                "Filter Gender:",
                options=list(df["gender"].unique()),
                default=list(df["gender"].unique())
            )
        with f_col4:
            search_id = st.text_input("Search Student ID:", "")

        filtered_df = df[
            (df["performance_category"].isin(sel_cat)) &
            (df["attendance_percentage"] >= min_att) &
            (df["attendance_percentage"] <= max_att) &
            (df["gender"].isin(sel_gender))
        ]

        if search_id.strip():
            filtered_df = filtered_df[filtered_df["student_id"].str.contains(search_id.strip(), case=False, na=False)]

        st.caption(f"Showing {len(filtered_df):,} of {len(df):,} total records")
        st.dataframe(filtered_df, use_container_width=True, height=360)

        # Download Filtered Data Button
        csv_data = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Filtered Records as CSV",
            data=csv_data,
            file_name="SmartLearn_Filtered_Students.csv",
            mime="text/csv"
        )

        st.markdown("---")
        st.subheader("Statistical Summary (Numerical Attributes)")
        st.dataframe(df.describe().T.style.format("{:.2f}"), use_container_width=True)

        st.markdown("---")
        st.subheader("Feature Missing Value & Type Audit")
        col_type, col_miss = st.columns(2)
        with col_type:
            type_df = pd.DataFrame(list(summary["dtypes"].items()), columns=["Column", "Pandas Data Type"])
            st.table(type_df)
        with col_miss:
            miss_df = pd.DataFrame(list(summary["missing_values"].items()), columns=["Column", "Missing Count"])
            miss_df["Missing %"] = (miss_df["Missing Count"] / len(df)) * 100
            st.table(miss_df)

    with tab_dict:
        st.subheader("Official Data Dictionary & Schema Specification")
        st.caption("Detailed pedagogical description of all student attributes, data types, value domains, and machine learning roles.")
        dict_df = pd.DataFrame(DATA_DICTIONARY)
        st.dataframe(dict_df, use_container_width=True, height=500)

        st.markdown("""
            > **Pedagogical Note for Syllabus Assignment 1 & 3:**
            > In statistical machine learning, dataset creation and curation require defining clear feature boundaries,
            > avoiding data target leakage (such as leaking final exam scores into training features), and establishing consistent data types.
        """)

    with tab_upload:
        st.subheader("Upload Custom Student Dataset (CSV)")
        st.caption("Upload your college or university student dataset to dynamically explore and analyze custom cohorts.")

        uploaded_custom = st.file_uploader("Upload CSV File", type=["csv"], key="custom_data_upload")
        if uploaded_custom is not None:
            try:
                custom_df = pd.read_csv(uploaded_custom)
                is_valid, missing, msg = validate_student_data(custom_df)
                if is_valid:
                    st.success("✅ Dataset Validation Successful! All required student features are verified.")
                    st.session_state["active_dataset"] = custom_df
                    st.dataframe(custom_df.head(10), use_container_width=True)
                    st.info("The uploaded dataset is now set as the active dataset across the application.")
                else:
                    st.error(f"❌ Validation Error: {msg}")
                    st.warning(f"Please ensure your CSV file includes the following columns:\n{', '.join(missing)}")
            except Exception as e:
                st.error(f"Failed to read CSV: {str(e)}")

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from src.preprocessing import load_student_dataset
    df_sample = load_student_dataset()
    render_data_explorer(df_sample)

