"""
app.py  —  Student Performance Evaluator
Streamlit UI with AUTO-TRAINING if model files are not found.
Run with:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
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

# ═══════════════════════════════════════════════
# AUTO-TRAIN if model files are missing
# ═══════════════════════════════════════════════

def train_and_save():
    from sklearn.neural_network import MLPClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    data = {
        'attendance':  [81,44,90,50,53,32,51,82,31,59,67,31,93,89,50,62,87,51,78,88,71,89,44,91,91,76,91,80,84,93,32,80,36,50,68,47,33,89,43,38,82,31,89,100,73,37,76,64,65,79,33,31,35,83,33,83,92,47,73,63,91,43,77,44,91,69,82,53,55,89,70,58,44,74,94,100,38,30,37,92,40,37,64,64,62,34,70,57,36,41,63,62,77,52,91,66,73,64,94,76,79,52,60,71,36,45,89,31,30,77,41,98,66,61,38,48,77,32,49,53,83,62,53,65,67,54,47,95,83,64,90,70,62,69,68,30,40,86,59,61,69,82,70,55,62,53,65,67,54,47,95,83,64,90,70,62,69,68,30,40,86,62,91,32,56,43,38,71,52,50,77,94,37,45,43,55,62,78,65,71,36,45,89,31,30,77,41,98,66,61,38,48,77,32,49,53,83,62,53,65,67,54,47,95,46,73,98,99,40,45,88,99,32,49,88,65,48,96,48,49,100,81,62,69,68,30,40,86,79,52,60,71,36,45,89,31,30,77,41,98,66,61,38,48,77,32,49,53,83,62,53,65,67,54,47,95,83,64,90,70,62,69,68],
        'assignment':  [56,55,100,43,81,62,44,82,57,87,42,75,94,70,64,47,88,45,76,85,79,93,67,97,67,63,95,75,58,100,55,71,83,53,88,53,47,65,59,40,86,47,71,82,89,71,65,69,77,74,56,46,58,59,48,94,92,71,57,70,94,15,77,78,59,69,66,67,78,78,80,70,57,80,69,75,67,38,55,84,52,68,73,80,92,57,83,57,49,52,64,64,74,60,80,84,73,63,55,78,69,45,89,97,37,38,81,37,47,65,68,82,59,70,46,60,54,69,73,85,87,72,59,62,90,47,70,80,80,66,69,55,74,55,58,83,78,78,97,70,75,91,83,69,68,74,62,90,47,70,80,80,66,69,55,74,55,58,83,41,74,82,91,74,73,62,52,84,57,85,86,78,53,50,70,80,67,83,76,59,97,37,38,81,37,47,65,68,82,59,70,46,60,54,69,73,85,87,72,59,62,90,47,70,80,75,89,94,49,38,67,100,38,66,76,57,75,77,67,45,78,77,76,70,83,78,46,72,69,45,89,97,37,38,81,37,47,65,68,82,59,70,46,60,54,69,73,85,87,72,59,62,90,47,70,80,80,66,69,55,74],
        'quiz':        [45,20,85,36,65,69,44,61,62,72,56,28,64,53,67,48,81,67,57,75,42,67,52,70,89,48,91,83,70,100,16,74,34,40,96,49,50,89,53,40,69,26,50,53,80,73,74,56,54,48,25,53,47,49,54,97,81,56,42,65,61,23,67,59,41,82,81,14,55,45,92,47,34,67,42,66,33,25,73,100,43,64,59,39,83,38,66,64,61,74,39,75,32,88,56,47,63,35,64,89,50,66,95,70,26,53,95,34,50,62,78,64,53,79,47,38,61,50,60,77,82,60,24,65,67,45,65,82,89,71,58,58,22,61,63,68,83,78,100,82,49,83,69,65,41,65,67,45,65,82,89,71,58,58,22,61,63,68,83,41,43,89,67,91,52,39,59,44,55,66,53,45,79,54,48,57,67,53,76,65,91,26,53,95,34,50,62,78,64,53,79,47,38,61,50,60,77,82,60,24,65,67,45,65,48,83,65,59,36,64,100,58,56,81,49,84,74,36,30,76,55,68,77,44,83,78,99,50,66,95,70,26,53,95,34,50,62,78,64,53,79,47,38,61,50,60,77,82,60,24,65,67,45,65,71,58,58,22,61,63,68],
        'mid':         [43,35,62,35,66,18,29,61,37,58,47,4,82,48,41,45,74,52,61,90,37,80,41,74,67,43,78,87,37,68,33,38,54,35,41,15,0,43,53,33,61,16,53,64,51,58,76,37,85,42,19,50,68,50,50,69,56,61,61,52,66,21,41,71,74,51,88,31,56,50,73,48,49,38,30,84,28,26,57,100,52,42,52,44,54,43,54,74,54,21,90,68,83,32,55,65,68,49,25,40,47,59,100,59,6,48,61,42,48,37,57,85,53,70,23,71,37,62,62,48,84,57,57,45,53,40,48,100,54,70,75,50,78,85,77,68,36,68,83,64,54,71,79,63,54,45,53,40,48,100,54,70,75,50,78,85,77,68,36,68,77,72,73,65,37,83,45,40,52,56,83,58,54,63,8,63,68,68,42,70,72,6,48,61,42,48,37,57,85,53,70,23,71,37,62,62,48,84,57,57,62,49,56,59,69,62,82,77,53,5,49,87,26,49,75,33,35,56,6,45,70,65,71,62,38,84,59,60,47,59,100,59,6,48,61,42,48,37,57,85,53,70,23,71,37,62,62,48,84,57,57,45,53,40,70,75,50,78,85,77,68],
        'study_hours': [1,1,8,2,12,15,8,7,10,10,2,6,6,3,11,2,12,1,6,12,5,14,14,11,9,1,15,15,7,15,5,5,14,2,11,3,7,6,12,2,6,2,2,2,14,15,11,3,15,2,4,9,6,1,8,15,12,14,7,10,3,1,5,13,4,10,8,1,10,1,12,4,8,5,2,6,5,2,13,14,11,11,11,3,15,9,7,7,15,11,6,8,4,8,4,8,9,3,3,11,4,4,10,10,3,9,13,2,15,4,2,8,1,4,8,8,1,12,5,9,9,5,6,10,10,2,11,8,11,6,5,1,9,6,14,11,2,14,15,8,6,8,15,14,4,10,10,2,11,8,11,6,5,1,9,6,14,11,2,14,15,6,2,8,5,10,5,7,8,3,1,6,2,5,1,10,8,11,15,2,7,3,9,13,2,15,4,2,8,1,4,8,8,1,12,5,9,9,5,6,10,10,2,11,2,1,2,2,10,6,3,3,15,9,7,5,10,12,7,9,1,7,6,3,12,9,5,13,8,4,4,10,10,3,9,13,2,15,4,2,8,1,4,8,8,1,12,5,9,9,5,6,10,10,9,6,5,1,9,6,14],
        'result':      [0,0,1,0,1,0,0,1,0,1,0,0,1,0,1,0,1,0,1,1,0,1,0,1,1,0,1,1,1,1,0,1,0,0,1,0,0,1,0,0,1,0,1,1,1,0,1,0,1,1,0,0,0,0,0,1,1,0,0,0,1,0,1,1,0,1,1,0,0,0,1,0,0,1,0,1,0,0,0,1,0,0,1,0,1,0,1,1,1,0,1,1,0,0,1,1,1,0,0,1,1,1,1,0,0,0,1,0,0,1,1,1,0,1,0,0,1,0,1,1,1,1,0,1,1,0,0,1,1,1,0,0,0,1,1,1,0,1,1,0,1,1,1,1,0,1,1,0,0,1,1,1,0,0,0,1,1,1,0,1,1,1,0,1,0,0,1,0,0,1,1,1,0,1,0,0,1,0,1,1,1,0,1,1,0,0,1,1,1,0,0,0,1,1,1,0,1,1,0,1,1,1,1,0,1,1,0,0,1,1,1,0,0,0,1,1,1,0,1,1,0,1,1,1,1,0,1,1,0,0,1,1,1,0,0,0,1,1,1,0,1,1,0,1,1,1,1,0,1,1,0,0,1,1,1,0,0,0,1,1,1]
    }

    min_len = min(len(v) for v in data.values())
    data = {k: v[:min_len] for k, v in data.items()}
    data['result'] = [1 if r >= 1 else 0 for r in data['result']]

    df = pd.DataFrame(data)
    X = df[['attendance', 'assignment', 'quiz', 'mid', 'study_hours']]
    y = df['result']

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    mdl = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu',
                        solver='adam', max_iter=500, random_state=42,
                        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20)
    mdl.fit(X_train_scaled, y_train)

    joblib.dump(mdl,    'model.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    return mdl, scaler


@st.cache_resource
def load_artifacts():
    if not os.path.exists('model.joblib') or not os.path.exists('scaler.joblib'):
        return train_and_save()
    return joblib.load('model.joblib'), joblib.load('scaler.joblib')


model, scaler = load_artifacts()


# ═══════════════════════════════════════════════
# EVALUATE STUDENT FUNCTION (Task 7)
# ═══════════════════════════════════════════════

def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    features        = np.array([[attendance, assignment, quiz, mid, study_hours]], dtype=float)
    features_scaled = scaler.transform(features)
    prediction      = int(model.predict(features_scaled)[0])
    probs           = model.predict_proba(features_scaled)[0]
    pass_prob       = round(float(probs[1]) * 100, 2)
    fail_prob       = round(float(probs[0]) * 100, 2)

    if prediction == 1:
        interp = ("🌟 Excellent – very high chance of passing!" if pass_prob >= 80
                  else "✅ Good – likely to pass, keep it up!" if pass_prob >= 60
                  else "⚠️ Borderline pass – some improvement needed.")
    else:
        interp = ("❌ High risk of failure – significant improvement required." if fail_prob >= 80
                  else "⚠️ Likely to fail – focus on weak areas." if fail_prob >= 60
                  else "🔶 At risk – close call, improvement can turn this around.")

    return {"result": prediction, "label": "Pass" if prediction == 1 else "Fail",
            "pass_prob": pass_prob, "fail_prob": fail_prob, "interpretation": interp}


# ═══════════════════════════════════════════════
# UI
# ═══════════════════════════════════════════════

st.markdown("""
<h1 style='text-align:center;color:#4A90E2;'>🎓 Student Performance Evaluator</h1>
<p style='text-align:center;color:gray;'>Powered by an Artificial Neural Network (ANN)</p>
<hr/>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    Predicts **Pass / Fail** using a trained ANN.

    **Model:** MLPClassifier (sklearn)
    **Layers:** 64 → 32 neurons
    **Activation:** ReLU | **Optimizer:** Adam
    """)
    st.divider()
    st.markdown("**Features:** Attendance · Assignment · Quiz · Mid-term · Study Hours")

st.subheader("📝 Enter Student Information")
col1, col2 = st.columns(2)
with col1:
    attendance  = st.slider("Attendance (%)",     0, 100, 75)
    assignment  = st.slider("Assignment Marks",   0, 100, 70)
    quiz        = st.slider("Quiz Marks",         0, 100, 65)
with col2:
    mid         = st.slider("Mid-term Marks",     0, 100, 60)
    study_hours = st.slider("Study Hours / Week", 0,  15,  7)

st.divider()
if st.button("🔮 Evaluate Student", type="primary", use_container_width=True):
    r = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    st.subheader("📈 Prediction Result")
    if r["result"] == 1:
        st.success(f"## ✅  {r['label']}  —  {r['pass_prob']}% confidence")
    else:
        st.error(f"## ❌  {r['label']}  —  {r['fail_prob']}% confidence")
    st.markdown(f"**{r['interpretation']}**")

    st.divider()
    st.subheader("📊 Probability Breakdown")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Pass Probability", f"{r['pass_prob']}%")
        st.progress(r['pass_prob'] / 100)
    with c2:
        st.metric("Fail Probability", f"{r['fail_prob']}%")
        st.progress(r['fail_prob'] / 100)

    st.divider()
    st.subheader("💡 Personalised Advice")
    tips = []
    if attendance   < 75: tips.append("📅 **Low attendance.** Aim for at least 75%.")
    if assignment   < 60: tips.append("📝 **Weak assignment marks.** Complete all tasks on time.")
    if quiz         < 60: tips.append("❓ **Quiz performance needs work.** Practice regularly.")
    if mid          < 50: tips.append("📚 **Low mid-term marks.** Revise core concepts.")
    if study_hours  <  5: tips.append("⏰ **Very low study hours.** Aim for at least 5 hrs/week.")
    if tips:
        for t in tips: st.warning(t)
    else:
        st.success("🎉 Great overall profile! Keep up the good work.")

st.divider()
st.markdown("<p style='text-align:center;color:gray;font-size:12px;'>ANN Student Evaluator · scikit-learn + Streamlit</p>", unsafe_allow_html=True)
