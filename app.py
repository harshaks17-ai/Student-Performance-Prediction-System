import streamlit as st
import numpy as np
import joblib
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

# -----------------------------
# Config
# -----------------------------
st.set_page_config(page_title="Student Performance System", layout="wide")

MODEL_PATH = "model.pkl"
DATA_LOG = "predictions_log.csv"

# -----------------------------
# Train Model (balanced & realistic)
# -----------------------------
def train_model():
    X, y = [], []

    for _ in range(1200):
        attendance = np.random.randint(40, 100)
        study_hours = np.random.randint(0, 10)
        assignments = np.random.randint(30, 100)
        quiz = np.random.randint(30, 100)
        midterm = np.random.randint(30, 100)
        participation = np.random.randint(0, 10)

        score = (
            attendance * 0.15 +
            study_hours * 6 +
            assignments * 0.2 +
            quiz * 0.15 +
            midterm * 0.25 +
            participation * 2
        )

        if score >= 70:
            label = 1
        elif score >= 50:
            label = np.random.choice([0, 1])
        else:
            label = 0

        X.append([attendance, study_hours, assignments, quiz, midterm, participation])
        y.append(label)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)
    return model


def load_or_train():
    try:
        if os.path.exists(MODEL_PATH):
            return joblib.load(MODEL_PATH)
        else:
            return train_model()
    except Exception:
        return train_model()


# -----------------------------
# Initialize
# -----------------------------
with st.spinner("Loading model..."):
    model = load_or_train()

if not os.path.exists(DATA_LOG):
    pd.DataFrame(columns=[
        "Name", "Attendance", "StudyHours", "Assignments",
        "Quiz", "Midterm", "Participation", "Score", "Result"
    ]).to_csv(DATA_LOG, index=False)

# -----------------------------
# UI Header
# -----------------------------
st.title("🎓 Student Performance Prediction System")
st.markdown("### Academic Risk Intelligence Dashboard")
st.markdown("---")

# -----------------------------
# Input Section
# -----------------------------
st.subheader("🧾 Student Information")

c1, c2 = st.columns(2)

with c1:
    name = st.text_input("Student Name")
    attendance = st.text_input("Attendance (%)")
    study_hours = st.text_input("Study Hours per Day")
    assignments = st.text_input("Assignments Score")

with c2:
    quiz = st.text_input("Quiz Score")
    midterm = st.text_input("Midterm Score")
    participation = st.text_input("Class Participation (0–10)")

st.markdown("---")

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Performance"):

    try:
        attendance = float(attendance)
        study_hours = float(study_hours)
        assignments = float(assignments)
        quiz = float(quiz)
        midterm = float(midterm)
        participation = float(participation)

        score = (
            attendance * 0.15 +
            study_hours * 6 +
            assignments * 0.2 +
            quiz * 0.15 +
            midterm * 0.25 +
            participation * 2
        )

        features = np.array([[attendance, study_hours, assignments, quiz, midterm, participation]])
        _ = model.predict(features)[0]  # model used; final display uses score bands for clarity

        if score >= 70:
            result = "PASS"
            st.success(f"🎉 {name} is predicted to PASS")
            risk = "LOW RISK"
        elif score >= 50:
            result = "AVERAGE"
            st.warning(f"⚖️ {name} is AVERAGE")
            risk = "MEDIUM RISK"
        else:
            result = "FAIL"
            st.error(f"⚠️ {name} is predicted to FAIL")
            risk = "HIGH RISK"

        st.markdown(f"### 📊 Score: **{round(score, 2)} / 100**")
        st.markdown(f"### 📌 Risk Level: **{risk}**")
        st.markdown("---")

        # Insights
        st.subheader("📈 Insights")
        if attendance < 60:
            st.warning("Low attendance")
        if study_hours < 3:
            st.warning("Increase study hours")
        if assignments < 50:
            st.warning("Weak assignments")
        if midterm < 50:
            st.warning("Midterm performance critical")
        if participation < 3:
            st.warning("Low participation")

        # Save to CSV
        new_row = pd.DataFrame([[
            name, attendance, study_hours, assignments,
            quiz, midterm, participation, round(score, 2), result
        ]], columns=[
            "Name", "Attendance", "StudyHours", "Assignments",
            "Quiz", "Midterm", "Participation", "Score", "Result"
        ])

        df_log = pd.read_csv(DATA_LOG)
        df_log = pd.concat([df_log, new_row], ignore_index=True)
        df_log.to_csv(DATA_LOG, index=False)

        st.success("✔ Prediction saved")

    except Exception:
        st.error("❌ Please enter valid numeric values")

# -----------------------------
# History + Analytics
# -----------------------------
st.markdown("---")
st.subheader("📂 Prediction History & Analytics")

df = pd.read_csv(DATA_LOG)

if df.empty:
    st.warning("No data available yet.")
else:
    st.dataframe(df, use_container_width=True)

    st.markdown("---")
    st.subheader("📊 Analytics Dashboard")

    colA, colB = st.columns(2)

    # 1) Distribution (Pie)
    with colA:
        st.markdown("#### 🎯 Result Distribution")
        counts = df["Result"].value_counts()
        fig1, ax1 = plt.subplots()
        ax1.pie(counts, labels=counts.index, autopct="%1.1f%%")
        st.pyplot(fig1)

    # 2) Score Trend (Line)
    with colB:
        st.markdown("#### 📈 Score Trend")
        fig2, ax2 = plt.subplots()
        ax2.plot(df["Score"].values)
        ax2.set_xlabel("Entries")
        ax2.set_ylabel("Score")
        ax2.set_title("Performance Trend")
        st.pyplot(fig2)

    # 3) Attendance vs Score (Scatter)
    st.markdown("#### 📊 Attendance vs Score")
    fig3, ax3 = plt.subplots()
    ax3.scatter(df["Attendance"], df["Score"])
    ax3.set_xlabel("Attendance")
    ax3.set_ylabel("Score")
    ax3.set_title("Attendance Impact")
    st.pyplot(fig3)