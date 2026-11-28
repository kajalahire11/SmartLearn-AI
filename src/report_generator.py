"""
SmartLearn AI - Report Generation Module
Generates downloadable CSVs and professional PDF academic diagnostic reports
using ReportLab.
"""

import os
import sys
import io

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def generate_student_pdf_report(student_data, prediction_result):
    """
    Generates a professional academic diagnostic PDF report for a student.
    Returns bytes of the generated PDF document.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1E293B"),
        fontName="Helvetica-Bold",
        alignment=0
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#64748B"),
        fontName="Helvetica"
    )

    heading2_style = ParagraphStyle(
        "ReportH2",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0F172A"),
        fontName="Helvetica-Bold",
        spaceBefore=10,
        spaceAfter=6
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155"),
        fontName="Helvetica"
    )

    story = []

    # Header
    story.append(Paragraph("SmartLearn AI – Student Academic Diagnostic Report", title_style))
    story.append(Paragraph("System Tagline: Understand Performance. Predict Potential. Improve Learning.", subtitle_style))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2563EB"), spaceBefore=2, spaceAfter=12))

    # Student Profile Table
    story.append(Paragraph("1. Student Profile & Academic Parameters", heading2_style))
    
    profile_data = [
        ["Parameter", "Observed Value", "Standard Benchmark", "Status"],
        ["Age", str(student_data.get("age", 20)), "18 - 23 yrs", "Normal"],
        ["Gender", str(student_data.get("gender", "N/A")), "Demographic", "Recorded"],
        ["Attendance", f"{student_data.get('attendance_percentage', 0)}%", ">= 75.0%", 
         "Optimal" if float(student_data.get('attendance_percentage', 0)) >= 75 else "At Risk"],
        ["Daily Study Hours", f"{student_data.get('study_hours_per_day', 0)} hrs", ">= 4.0 hrs/day",
         "Sufficient" if float(student_data.get('study_hours_per_day', 0)) >= 4 else "Needs Boost"],
        ["Previous Exam Score", f"{student_data.get('previous_exam_score', 0)}/100", ">= 60.0",
         "Solid" if float(student_data.get('previous_exam_score', 0)) >= 60 else "Remedial Needed"],
        ["Assignment Score", f"{student_data.get('assignment_score', 0)}/100", ">= 65.0",
         "Consistent" if float(student_data.get('assignment_score', 0)) >= 65 else "Below Target"],
        ["Internal Marks", f"{student_data.get('internal_marks', 0)}/30", ">= 18.0",
         "Satisfactory" if float(student_data.get('internal_marks', 0)) >= 18 else "Critical"],
        ["Nightly Sleep", f"{student_data.get('sleep_hours', 0)} hrs", "7.0 - 8.5 hrs",
         "Adequate" if float(student_data.get('sleep_hours', 0)) >= 6.5 else "Deprived"]
    ]

    t1 = Table(profile_data, colWidths=[150, 120, 130, 130])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
    ]))
    story.append(t1)
    story.append(Spacer(1, 14))

    # Prediction Summary
    story.append(Paragraph("2. Machine Learning Prediction & Outcome Confidence", heading2_style))
    pred_cat = prediction_result.get("predicted_category", "N/A")
    conf = prediction_result.get("confidence", 0.0)
    model_name = prediction_result.get("model_used", "Random Forest")
    support_flag = prediction_result.get("support_needed", "No")

    pred_summary = [
        ["Model Evaluator", model_name],
        ["Predicted Performance Tier", pred_cat.upper()],
        ["Prediction Confidence", f"{conf:.1f}%"],
        ["Academic Intervention Required?", support_flag]
    ]
    t2 = Table(pred_summary, colWidths=[200, 330])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
    ]))
    story.append(t2)
    story.append(Spacer(1, 14))

    # Recommendations
    story.append(Paragraph("3. Actionable Study & Pedagogical Recommendations", heading2_style))
    recs = prediction_result.get("recommendations", [])
    for idx, r in enumerate(recs, 1):
        story.append(Paragraph(f"• <b>Point {idx}:</b> {r}", body_style))
        story.append(Spacer(1, 4))

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#CBD5E1"), spaceBefore=5, spaceAfter=10))
    disclaimer = ("<i>Disclaimer: This document is an algorithmic prediction output generated by SmartLearn AI for "
                  "academic advisory guidance. It does not represent an irrevocable institutional grading decision.</i>")
    story.append(Paragraph(disclaimer, ParagraphStyle("Disc", parent=body_style, fontSize=7.5, textColor=colors.HexColor("#94A3B8"))))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

def generate_model_benchmark_pdf(comparison_df):
    """
    Generates a PDF benchmark report comparing all 4 ML models.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("Title", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#1E293B"))
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#334155"))

    story = [
        Paragraph("SmartLearn AI – Machine Learning Models Benchmark Report", title_style),
        Paragraph("Evaluation across KNN, Decision Tree, Random Forest, and Gaussian Naive Bayes", body_style),
        Spacer(1, 10),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2563EB"), spaceBefore=2, spaceAfter=12)
    ]

    # Convert DataFrame to table format
    headers = list(comparison_df.columns)
    table_data = [headers]
    for _, row in comparison_df.iterrows():
        row_str = [f"{val:.4f}" if isinstance(val, (float, int)) and not isinstance(val, bool) and "Time" not in col else str(val) 
                   for col, val in zip(headers, row)]
        table_data.append(row_str)

    t = Table(table_data, colWidths=[110, 80, 70, 70, 70, 70, 70])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
    ]))
    story.append(t)

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

