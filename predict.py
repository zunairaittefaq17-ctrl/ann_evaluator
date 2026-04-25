"""
predict.py
==========
Task 7: Core evaluation function for new students.
Loads saved model + scaler and exposes evaluate_student().
Can also be run from the command line for quick testing.
"""

import numpy as np
import joblib


# ─────────────────────────────────────────────
# Load artefacts (done once at import time)
# ─────────────────────────────────────────────
try:
    _model  = joblib.load('model.joblib')
    _scaler = joblib.load('scaler.joblib')
except FileNotFoundError:
    raise RuntimeError(
        "model.joblib or scaler.joblib not found.\n"
        "Run  python train_ann.py  first to generate them."
    )


# ═══════════════════════════════════════════════
# TASK 7 – CORE EVALUATION FUNCTION
# ═══════════════════════════════════════════════

def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    """
    Evaluate a new student's performance using the trained ANN.

    Parameters
    ----------
    attendance   : int / float  — attendance percentage (0–100)
    assignment   : int / float  — assignment marks    (0–100)
    quiz         : int / float  — quiz marks          (0–100)
    mid          : int / float  — mid-term marks      (0–100)
    study_hours  : int / float  — weekly study hours  (0–15)

    Returns
    -------
    dict with keys:
        result       : int   — 0 (Fail) or 1 (Pass)
        label        : str   — "Pass" or "Fail"
        confidence   : float — probability of the predicted class (%)
        pass_prob    : float — probability of Pass  (%)
        fail_prob    : float — probability of Fail  (%)
        interpretation : str — human-readable summary
    """
    # Build feature array
    features = np.array([[attendance, assignment, quiz, mid, study_hours]],
                        dtype=float)

    # Apply the SAME scaling used during training
    features_scaled = _scaler.transform(features)

    # Predict class and probability
    prediction   = int(_model.predict(features_scaled)[0])
    probabilities = _model.predict_proba(features_scaled)[0]  # [P(Fail), P(Pass)]

    pass_prob = round(float(probabilities[1]) * 100, 2)
    fail_prob = round(float(probabilities[0]) * 100, 2)
    confidence = pass_prob if prediction == 1 else fail_prob

    # Build interpretation
    if prediction == 1:
        if pass_prob >= 80:
            interpretation = "🌟 Excellent – very high chance of passing."
        elif pass_prob >= 60:
            interpretation = "✅ Good – likely to pass, keep it up!"
        else:
            interpretation = "⚠️  Borderline pass – some improvement needed."
    else:
        if fail_prob >= 80:
            interpretation = "❌ High risk of failure – significant improvement required."
        elif fail_prob >= 60:
            interpretation = "⚠️  Likely to fail – focus on weak areas."
        else:
            interpretation = "🔶 At risk – close call, improvement can turn this around."

    return {
        "result"        : prediction,
        "label"         : "Pass" if prediction == 1 else "Fail",
        "confidence"    : confidence,
        "pass_prob"     : pass_prob,
        "fail_prob"     : fail_prob,
        "interpretation": interpretation,
    }


# ─────────────────────────────────────────────
# TASK 9 Option A – Command-line interface
# ─────────────────────────────────────────────
def _cli():
    print("\n" + "=" * 50)
    print("  🎓 Student Performance Evaluator (CLI)")
    print("=" * 50)

    try:
        attendance   = float(input("Attendance   (0–100) : "))
        assignment   = float(input("Assignment   (0–100) : "))
        quiz         = float(input("Quiz         (0–100) : "))
        mid          = float(input("Mid-term     (0–100) : "))
        study_hours  = float(input("Study hours/week (0–15): "))
    except ValueError:
        print("❌ Invalid input. Please enter numeric values.")
        return

    result = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    print("\n" + "─" * 50)
    print(f"  Prediction   : {result['label']}")
    print(f"  Confidence   : {result['confidence']}%")
    print(f"  Pass prob    : {result['pass_prob']}%")
    print(f"  Fail prob    : {result['fail_prob']}%")
    print(f"  {result['interpretation']}")
    print("─" * 50 + "\n")


if __name__ == "__main__":
    _cli()
