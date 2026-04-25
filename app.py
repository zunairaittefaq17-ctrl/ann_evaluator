"""
app.py
======
Task 9 Option B – Streamlit UI for the Student Performance Evaluator
Run with:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import joblib
import os

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Evaluator",
    page_icon="🎓",
    layout="centered",
)

# ─────────────────────────────────────────────
# Load model & scaler (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    if not os.path.exists("model.joblib") or not os.path.exists("scaler.joblib"):
        st.error("❌ model.joblib or scaler.joblib not found. Run train_ann.py first.")
        st.stop()
    model  = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

model, scaler = load_artifacts()

# ─────────────────────────────────────────────
# Import evaluate_student function
# ─────────────────────────────────────────────
from predict import evaluate_student

# ═══════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════
st.markdown("""
<h1 style='text-align:center; color:#4A90E2;'>🎓 Student Performance Evaluator</h1>
<p style='text-align:center; color:gray;'>Powered by an Artificial Neural Network (ANN)</p>
<hr/>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# SIDEBAR – About
# ═══════════════════════════════════════════════
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This app uses a trained **Multilayer Perceptron (ANN)**
    to predict whether a student will **Pass or Fail**
    based on academic metrics.

    **Model:** MLPClassifier (sklearn)  
    **Hidden layers:** 64 → 32 neurons  
    **Activation:** ReLU  
    **Optimizer:** Adam  
    """)
    st.divider()
    st.header("📊 Features Used")
    st.markdown("""
    - Attendance %
    - Assignment marks
    - Quiz marks
    - Mid-term marks
    - Weekly study hours
    """)

# ═══════════════════════════════════════════════
# INPUT FORM
# ═══════════════════════════════════════════════
st.subheader("📝 Enter Student Information")

col1, col2 = st.columns(2)

with col1:
    attendance = st.slider(
        "Attendance (%)", min_value=0, max_value=100, value=75,
        help="Percentage of classes attended"
    )
    assignment = st.slider(
        "Assignment Marks", min_value=0, max_value=100, value=70,
        help="Marks obtained in assignments (out of 100)"
    )
    quiz = st.slider(
        "Quiz Marks", min_value=0, max_value=100, value=65,
        help="Marks obtained in quizzes (out of 100)"
    )

with col2:
    mid = st.slider(
        "Mid-term Marks", min_value=0, max_value=100, value=60,
        help="Mid-term exam marks (out of 100)"
    )
    study_hours = st.slider(
        "Study Hours / Week", min_value=0, max_value=15, value=7,
        help="Average hours spent studying per week"
    )

# ─────────────────────────────────────────────
# Live input summary
# ─────────────────────────────────────────────
with st.expander("🔍 Input Summary", expanded=False):
    st.json({
        "attendance"  : attendance,
        "assignment"  : assignment,
        "quiz"        : quiz,
        "mid"         : mid,
        "study_hours" : study_hours,
    })

# ═══════════════════════════════════════════════
# PREDICT BUTTON
# ═══════════════════════════════════════════════
st.divider()
predict_btn = st.button("🔮 Evaluate Student", type="primary", use_container_width=True)

if predict_btn:
    with st.spinner("Running ANN prediction …"):
        result = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    st.divider()
    st.subheader("📈 Prediction Result")

    # Main result badge
    if result["result"] == 1:
        st.success(f"## ✅  {result['label']}  ({result['pass_prob']}% confidence)")
    else:
        st.error(f"## ❌  {result['label']}  ({result['fail_prob']}% confidence)")

    st.markdown(f"**{result['interpretation']}**")

    # Probability bars
    st.divider()
    st.subheader("📊 Probability Breakdown")

    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Pass Probability", f"{result['pass_prob']}%")
        st.progress(result['pass_prob'] / 100)
    with col_b:
        st.metric("Fail Probability", f"{result['fail_prob']}%")
        st.progress(result['fail_prob'] / 100)

    # Advice
    st.divider()
    st.subheader("💡 Personalized Advice")

    advice = []
    if attendance < 75:
        advice.append("📅 **Attendance is low.** Aim for at least 75% attendance.")
    if assignment < 60:
        advice.append("📝 **Assignment marks are weak.** Complete all assignments on time.")
    if quiz < 60:
        advice.append("❓ **Quiz performance needs improvement.** Practice regularly.")
    if mid < 50:
        advice.append("📚 **Mid-term marks are below average.** Revise core concepts.")
    if study_hours < 5:
        advice.append("⏰ **Study hours are very low.** Try to study at least 5 hours/week.")

    if advice:
        for tip in advice:
            st.warning(tip)
    else:
        st.success("🎉 Great overall profile! Keep up the good work.")

# ═══════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════
st.divider()
st.markdown(
    "<p style='text-align:center;color:gray;font-size:12px;'>"
    "ANN Student Evaluator · Built with scikit-learn & Streamlit"
    "</p>",
    unsafe_allow_html=True
)
