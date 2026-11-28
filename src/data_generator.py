"""
SmartLearn AI - Dataset Generator Module
Generates realistic, scientifically grounded synthetic datasets:
1. student_performance.csv (1,200 records for Core ML & Student Analytics)
2. student_feedback.csv (200 records for NLP Sentiment Classification)
3. sales_data_sample.csv (600 records for Syllabus Assignment 7 - Sales Clustering)
4. fake_news_sample.csv (350 records for Syllabus Assignment 9 - Fake News Classification)
"""

import os
import numpy as np
import pandas as pd

DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")

def generate_student_performance_dataset(num_records=1200, random_seed=42):
    """
    Generates realistic student academic performance data with documented sociological
    and pedagogical correlations, feature interactions, and realistic distributions.
    """
    np.random.seed(random_seed)
    os.makedirs(DATASET_DIR, exist_ok=True)

    student_ids = [f"STD{1001 + i}" for i in range(num_records)]
    ages = np.random.choice([18, 19, 20, 21, 22, 23], size=num_records, p=[0.25, 0.35, 0.20, 0.12, 0.05, 0.03])
    genders = np.random.choice(["Male", "Female", "Other"], size=num_records, p=[0.49, 0.49, 0.02])

    parental_education_levels = ["High School", "Associate Degree", "Bachelor's", "Master's", "Doctorate"]
    parental_education = np.random.choice(
        parental_education_levels, size=num_records, p=[0.25, 0.20, 0.35, 0.15, 0.05]
    )

    internet_access = np.random.choice(["Yes", "No"], size=num_records, p=[0.90, 0.10])
    extracurricular = np.random.choice(["No", "Low", "Moderate", "High"], size=num_records, p=[0.20, 0.35, 0.30, 0.15])

    # Study hours (1.0 to 10.0 hrs/day) - skewed slightly normal around 4.2
    study_hours = np.clip(np.random.normal(loc=4.5, scale=1.8, size=num_records), 1.0, 10.0).round(1)

    # Attendance percentage (45% to 100%) - beta distribution
    attendance = np.clip(np.random.beta(a=6, b=2, size=num_records) * 100, 45.0, 100.0).round(1)

    # Sleep hours (4.0 to 9.5 hrs)
    sleep_hours = np.clip(np.random.normal(loc=6.8, scale=1.1, size=num_records), 4.0, 9.5).round(1)

    # Previous Exam Score (35 to 98) correlated with study hours and attendance
    prev_latent = 0.35 * (attendance) + 2.5 * study_hours + np.random.normal(loc=25, scale=8, size=num_records)
    previous_exam = np.clip(prev_latent, 35.0, 98.0).round(1)

    # Assignment Score (40 to 100)
    assign_latent = 0.40 * previous_exam + 0.30 * attendance + np.random.normal(loc=15, scale=6, size=num_records)
    assignment_score = np.clip(assign_latent, 40.0, 100.0).round(1)

    # Internal Marks (out of 30, typical in Indian & global university curricula)
    internal_latent = (previous_exam / 100.0) * 15 + (assignment_score / 100.0) * 10 + (attendance / 100.0) * 5 + np.random.normal(0, 1.5, size=num_records)
    internal_marks = np.clip(internal_latent, 8.0, 30.0).round(1)

    # Final Exam Score Calculation with Realistic Weights
    # 30% previous exam + 25% assignment + 25% internal marks (scaled to 100) + 15% attendance + 1.2 * study hours + noise
    parent_factor = {"High School": -1.0, "Associate Degree": 0.0, "Bachelor's": 1.5, "Master's": 2.5, "Doctorate": 3.5}
    parent_boost = np.array([parent_factor[pe] for pe in parental_education])
    internet_boost = np.where(internet_access == "Yes", 2.0, -2.5)

    final_score_raw = (
        0.30 * previous_exam
        + 0.22 * assignment_score
        + 0.25 * (internal_marks / 30.0 * 100.0)
        + 0.15 * attendance
        + 0.8 * study_hours
        + parent_boost
        + internet_boost
        + np.random.normal(loc=0, scale=3.5, size=num_records)
    )

    final_exam_score = np.clip(final_score_raw, 24.0, 100.0).round(1)

    # Performance Category
    # Fail: < 50
    # Pass: 50 <= score < 65
    # Good: 65 <= score < 80
    # Distinction: >= 80
    categories = []
    support_needed = []
    for score, att, prev in zip(final_exam_score, attendance, previous_exam):
        if score < 50.0:
            categories.append("Fail")
        elif score < 65.0:
            categories.append("Pass")
        elif score < 80.0:
            categories.append("Good")
        else:
            categories.append("Distinction")

        if score < 50.0 or att < 65.0 or (prev < 45.0 and score < 55.0):
            support_needed.append("Yes")
        else:
            support_needed.append("No")

    df = pd.DataFrame({
        "student_id": student_ids,
        "age": ages,
        "gender": genders,
        "parental_education": parental_education,
        "internet_access": internet_access,
        "extracurricular_participation": extracurricular,
        "study_hours_per_day": study_hours,
        "attendance_percentage": attendance,
        "sleep_hours": sleep_hours,
        "previous_exam_score": previous_exam,
        "assignment_score": assignment_score,
        "internal_marks": internal_marks,
        "final_exam_score": final_exam_score,
        "performance_category": categories,
        "support_needed": support_needed
    })

    file_path = os.path.join(DATASET_DIR, "student_performance.csv")
    df.to_csv(file_path, index=False)
    print(f"Generated {len(df)} records in {file_path}")
    return df

def generate_student_feedback_dataset(num_records=220, random_seed=42):
    """
    Generates realistic student feedback comments labeled with sentiment
    for NLP Text Classification using TF-IDF and Multinomial Naive Bayes.
    """
    np.random.seed(random_seed)
    
    positive_samples = [
        "The professor explains machine learning concepts with great clarity and real-world intuition.",
        "Loved the hands-on lab sessions on decision trees and random forests. Very practical!",
        "Excellent support from faculty during project guidance and code debugging.",
        "The course curriculum is well structured and very industry relevant.",
        "Interactive quizzes and coding assignments made understanding complex algorithms enjoyable.",
        "Great lecture notes, responsive doubts clearing, and high quality reference materials.",
        "The Python programming examples helped bridge theoretical math with practical data science.",
        "Outstanding teaching pedagogy! The explanation of Naive Bayes theorem was memorable.",
        "The grading was transparent and feedback on assignments was constructive and timely.",
        "Campus lab resources and GPU access made training deep learning models smooth.",
        "The instructor was always approachable and motivated students to participate in hackathons.",
        "Comprehensive tutorials and very engaging classroom discussions.",
        "One of the best engineering electives I have taken in my entire degree.",
        "The practical demonstrations of K-Means clustering helped me solve real business datasets.",
        "Thorough and insightful feedback on my machine learning project submission.",
        "Great energy in lectures! Complex concepts like bias-variance tradeoff became crystal clear."
    ]

    neutral_samples = [
        "The syllabus is standard and covers textbook theory adequately.",
        "Course lectures are satisfactory, though the pace was slightly fast during math derivations.",
        "The assignments are moderately challenging and match standard university exam questions.",
        "Lab infrastructure is decent, though Python library versions needed manual updates.",
        "The mid-semester exam was balanced with both numerical problems and theory.",
        "Course materials are average and mostly rely on standard Scikit-learn documentation.",
        "Lectures were held on schedule and doubts were addressed during designated office hours.",
        "Grading was fair and completed within the expected university timeline.",
        "The slides provided a high level overview, but students need self-study for deeper concepts.",
        "The classroom size was quite large, making individual interaction somewhat limited.",
        "Content covered the syllabus systematically without exceeding standard requirements.",
        "Attendance was strictly monitored, but practical time in computer lab was sufficient."
    ]

    negative_samples = [
        "Too much emphasis on rote memorization of formulas rather than hands-on coding practice.",
        "The lab assistants were unhelpful and unable to resolve environment setup errors.",
        "Assignments were uploaded without clear rubric or submission deadline guidelines.",
        "The teaching pace was excessively rushed during advanced clustering and NLP topics.",
        "Outdated lab computers and frequent network disconnections hampered our project progress.",
        "Feedback on homework assignments was delayed by over four weeks.",
        "The lecture slides were copied verbatim from the textbook with little practical insight.",
        "Evaluation was inconsistent across batches with arbitrary grade penalties.",
        "Difficult to reach the professor outside of lecture hours for project mentorship.",
        "Lack of real-world datasets in class exercises; theoretical examples were overly simplistic.",
        "The classroom projector was faulty for two weeks and disrupted lecture comprehension.",
        "Too many dry theoretical proofs without demonstrating Python code in Jupyter notebooks."
    ]

    courses = ["CS401-Machine Learning", "CS402-Data Mining", "CS403-Deep Learning", "CS405-Artificial Intelligence"]
    aspects = ["Instruction", "Lab & Facilities", "Curriculum", "Assessment", "Support"]

    records = []
    feed_id = 1
    
    # Positive
    for _ in range(num_records // 3 + 15):
        text = np.random.choice(positive_samples)
        if np.random.rand() > 0.5:
            text += " " + np.random.choice(["Highly recommended!", "Really appreciated the effort.", "Gained solid skills.", "Great learning experience overall."])
        records.append({
            "feedback_id": f"FB{feed_id:04d}",
            "course_code": np.random.choice(courses),
            "aspect": np.random.choice(aspects),
            "feedback_text": text,
            "sentiment": "Positive"
        })
        feed_id += 1

    # Neutral
    for _ in range(num_records // 3):
        text = np.random.choice(neutral_samples)
        if np.random.rand() > 0.5:
            text += " " + np.random.choice(["Could be improved slightly.", "Acceptable for standard syllabus.", "Average experience.", "Needs moderate refinement."])
        records.append({
            "feedback_id": f"FB{feed_id:04d}",
            "course_code": np.random.choice(courses),
            "aspect": np.random.choice(aspects),
            "feedback_text": text,
            "sentiment": "Neutral"
        })
        feed_id += 1

    # Negative
    for _ in range(num_records // 3 + 10):
        text = np.random.choice(negative_samples)
        if np.random.rand() > 0.5:
            text += " " + np.random.choice(["Requires urgent improvement.", "Quite disappointing.", "Frustrating experience.", "Needs serious attention from department."])
        records.append({
            "feedback_id": f"FB{feed_id:04d}",
            "course_code": np.random.choice(courses),
            "aspect": np.random.choice(aspects),
            "feedback_text": text,
            "sentiment": "Negative"
        })
        feed_id += 1

    df = pd.DataFrame(records).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    file_path = os.path.join(DATASET_DIR, "student_feedback.csv")
    df.to_csv(file_path, index=False)
    print(f"Generated {len(df)} records in {file_path}")
    return df

def generate_sales_data_sample(num_records=600, random_seed=42):
    """
    Generates realistic sales_data_sample.csv for Syllabus Assignment 7:
    K-Means and Hierarchical Clustering on sales data.
    """
    np.random.seed(random_seed)
    
    product_lines = ["Classic Cars", "Motorcycles", "Planes", "Ships", "Trains", "Trucks and Buses", "Vintage Cars"]
    deal_sizes = ["Small", "Medium", "Large"]
    statuses = ["Shipped", "Resolved", "In Process", "Cancelled"]
    customers = [
        "Euro Shopping Channel", "Mini Gifts Distributors Ltd.", "Muscle Machine Inc",
        "RCShop", "Tokyo Collectables Ltd", "Danish Wholesale Imports", "Corrida Auto Replicas",
        "Land of Toys Inc.", "Technics Stores Inc.", "Signal Gift Stores"
    ]

    order_numbers = [10100 + i for i in range(num_records)]
    quantities = np.random.randint(10, 60, size=num_records)
    price_each = np.random.uniform(25.0, 100.0, size=num_records).round(2)
    sales = (quantities * price_each * np.random.uniform(0.95, 1.25, size=num_records)).round(2)

    msrp = (price_each * np.random.uniform(1.1, 1.4, size=num_records)).round(2)
    qtr = np.random.choice([1, 2, 3, 4], size=num_records)
    month = np.random.randint(1, 13, size=num_records)
    year = np.random.choice([2023, 2024, 2025], size=num_records, p=[0.3, 0.45, 0.25])

    deal_size_assigned = []
    for s in sales:
        if s < 2500:
            deal_size_assigned.append("Small")
        elif s < 5000:
            deal_size_assigned.append("Medium")
        else:
            deal_size_assigned.append("Large")

    df = pd.DataFrame({
        "ORDERNUMBER": order_numbers,
        "QUANTITYORDERED": quantities,
        "PRICEEACH": price_each,
        "SALES": sales,
        "ORDERDATE": [f"{y}-{m:02d}-{np.random.randint(1, 28):02d}" for y, m in zip(year, month)],
        "STATUS": np.random.choice(statuses, size=num_records, p=[0.85, 0.05, 0.07, 0.03]),
        "QTR_ID": qtr,
        "MONTH_ID": month,
        "YEAR_ID": year,
        "PRODUCTLINE": np.random.choice(product_lines, size=num_records),
        "MSRP": msrp,
        "CUSTOMERNAME": np.random.choice(customers, size=num_records),
        "DEALSIZE": deal_size_assigned
    })

    file_path = os.path.join(DATASET_DIR, "sales_data_sample.csv")
    df.to_csv(file_path, index=False)
    print(f"Generated {len(df)} records in {file_path}")
    return df

def generate_fake_news_sample(num_records=350, random_seed=42):
    """
    Generates realistic labeled fake_news_sample.csv for Syllabus Assignment 9:
    Fake News Detection using Text Classification and Naive Bayes.
    """
    np.random.seed(random_seed)

    real_headlines_and_bodies = [
        ("NASA James Webb Telescope Captures Deepest Image of Distant Galaxies",
         "Astronomers at NASA and ESA have released new high-resolution infrared observations revealing infant galaxies that formed within the first 400 million years following the Big Bang.", "Science"),
        ("Global Climate Summit Concludes With Historic Renewable Energy Transition Pact",
         "Delegates from over 190 countries ratified a binding agreement to triple global renewable electricity capacity by 2030 during the UN climate negotiations in Geneva.", "Environment"),
        ("Central Bank Moderates Benchmark Interest Rates Following Cooled Inflation Data",
         "The federal monetary policy committee reduced interest rates by 25 basis points citing persistent stabilization across consumer price indices and labor markets.", "Economy"),
        ("Researchers Engineer Drought-Resilient Wheat Strain to Protect Global Crop Yields",
         "Agricultural scientists published findings in Nature Genetics demonstrating a CRISPR-edited wheat variety that maintains high grain production under 35 percent less irrigation.", "Agriculture"),
        ("University Consortia Launch Open Source Quantum Computing Simulation Framework",
         "A global alliance of academic institutions unveiled an open-source SDK allowing students and computer science researchers to benchmark quantum error correction algorithms.", "Technology"),
        ("Health Authorities Roll Out Updated Dual-Strain Influenza Vaccines Nationwide",
         "Public health departments have commenced seasonal distribution of updated multi-strain influenza vaccines targeting recent dominant viral lineages.", "Health"),
        ("Electric Vehicles Surpass Thirty Percent Market Share in Major Metropolitan Transit",
         "Government transport ministries recorded unprecedented adoption rates for battery-electric buses and light commercial vehicles across top metropolitan hubs.", "Transportation"),
        ("Breakthrough Solid-State Battery Pilot Delivers 800 Kilometer Driving Range",
         "Materials researchers demonstrated a scalable solid-electrolyte battery cell achieving 1000 charge cycles while retaining over 88 percent original storage capacity.", "Science"),
        ("Supreme Court Delivers Unanimous Ruling on Digital Privacy and Cloud Data Ownership",
         "The apex constitutional court established that stored electronic metadata remains protected by fundamental fourth-amendment guarantees requiring judicial search warrants.", "Law"),
        ("International Space Station Crew Successfully Installs Advanced Solar Array Wings",
         "Spacewalking astronauts completed a seven-hour extravehicular excursion to bolt roll-out solar arrays onto the port truss segment of the orbital laboratory.", "Space")
    ]

    fake_headlines_and_bodies = [
        ("Secret Underground Pyramid Discovered Under Antarctica Ice Shelf by Tourist Submarine",
         "Conspiracy blogs claim an unauthorized exploration vessel documented giant crystal pyramids emitting electromagnetic frequencies beneath the Ross Ice Shelf.", "Conspiracy"),
        ("Scientists Confirm Drinking Boiled Celery Juice Completely Cures All Forms of Diabetes in 48 Hours",
         "Unverified viral social media posts claim that drinking concentrated celery broth dissolves metabolic disease overnight without pharmaceutical intervention.", "Health Hoax"),
        ("World Bank Announcing All Paper Currency Will Expire Next Friday at Midnight",
         "A viral audio message circulating on messaging apps falsely warns citizens to convert physical currency into gold bars before an alleged unannounced shutdown.", "Financial Scam"),
        ("NASA Admits Moon Has Artificial Titanium Crust Built by Extraterrestrial Architects",
         "Clickbait tabloids falsely misquote retired engineers claiming seismic moonquake experiments proved the celestial body is hollow and metallic.", "Conspiracy"),
        ("New Smartphone Software Update Secretly Emits Microwave Signals That Mind-Control Users",
         "Sensationalist blog rumors suggest standard operating system firmware patches transmit subliminal audio signals directing user shopping habits.", "Tech Hoax"),
        ("Astronomers Warn Giant Asteroid Made of Pure Gold Will Crash in Desert Tomorrow",
         "Spam newsletters claim an impending cosmic impact will flood precious metal markets and urge readers to purchase emergency survival shelters immediately.", "Scam"),
        ("School Board Bans the Number Zero Claiming It Causes Emotional Distress to Students",
         "Satirical content shared out of context falsely reports an educational district eliminated basic arithmetic integers to prevent test anxiety.", "Satire/Hoax"),
        ("Miracle Battery Runs Forever on Ambient WiFi Waves Without Ever Needing Charging",
         "Crowdfunding scam video claims a revolutionary perpetual pocket device powers houses indefinitely by capturing stray television and wireless signals.", "Tech Scam"),
        ("Secret Government AI Satellite Capable of Reading Citizens Thoughts Through Bathroom Mirrors",
         "Disinformation portal alleges orbital optical reconnaissance platforms utilize quantum radar to decipher neural brainwaves through household glass.", "Conspiracy"),
        ("Famous Celebrity Replaced by Genetic Android Clone After Failing to Attend Movie Premiere",
         "Tabloid gossip forum publishes fabricated backstage photos claiming an international actor was duplicated by synthetic biotechnology labs.", "Entertainment Fake")
    ]

    records = []
    # Real news
    for i in range(num_records // 2):
        headline, body, cat = real_headlines_and_bodies[i % len(real_headlines_and_bodies)]
        # Add realistic variability
        text = f"{headline}. {body} The peer-reviewed study and official spokesperson confirmed verified documentation."
        records.append({
            "news_id": f"NEWS_R_{i+1:04d}",
            "headline": headline,
            "text": text,
            "category": cat,
            "label": "Real"
        })

    # Fake news
    for i in range(num_records // 2):
        headline, body, cat = fake_headlines_and_bodies[i % len(fake_headlines_and_bodies)]
        text = f"{headline}. {body} Share this shock message before government censors delete this viral truth immediately!"
        records.append({
            "news_id": f"NEWS_F_{i+1:04d}",
            "headline": headline,
            "text": text,
            "category": cat,
            "label": "Fake"
        })

    df = pd.DataFrame(records).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    file_path = os.path.join(DATASET_DIR, "fake_news_sample.csv")
    df.to_csv(file_path, index=False)
    print(f"Generated {len(df)} records in {file_path}")
    return df

if __name__ == "__main__":
    generate_student_performance_dataset()
    generate_student_feedback_dataset()
    generate_sales_data_sample()
    generate_fake_news_sample()

