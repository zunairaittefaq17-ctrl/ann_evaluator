"""
train_ann.py
============
ANN-Based Student Performance Evaluator
Task 1–8: Load data, preprocess, build, train, evaluate, and save the model.
"""

# ─────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ═══════════════════════════════════════════════
# TASK 1 – UNDERSTAND THE DATASET
# ═══════════════════════════════════════════════
print("=" * 55)
print("  TASK 1: UNDERSTAND THE DATASET")
print("=" * 55)

df = pd.read_excel("dataset.xlsx")

print("\n📌 First 5 rows:")
print(df.head())

print(f"\n📌 Column names: {list(df.columns)}")
print(f"📌 Dataset shape: {df.shape}  ({df.shape[0]} students, {df.shape[1]} columns)")

print("\n📌 Column Descriptions:")
descriptions = {
    "attendance"  : "% of classes attended (0–100)",
    "assignment"  : "Assignment marks obtained (0–100)",
    "quiz"        : "Quiz marks (0–100)",
    "mid"         : "Mid-term exam marks (0–100)",
    "study_hours" : "Hours studied per week (0–15)",
    "result"      : "Pass (1) or Fail (0) — TARGET variable"
}
for col, desc in descriptions.items():
    print(f"  • {col:15s}: {desc}")

print("\n📌 Problem Type: CLASSIFICATION")
print("  Justification: 'result' is binary (0 = Fail, 1 = Pass).")
print("  The model predicts a discrete class, not a continuous value.")

print("\n📌 Class distribution:")
print(df['result'].value_counts().rename({0: "Fail (0)", 1: "Pass (1)"}))

# ═══════════════════════════════════════════════
# TASK 3 – DATA PREPROCESSING
# ═══════════════════════════════════════════════
print("\n" + "=" * 55)
print("  TASK 3: DATA PREPROCESSING")
print("=" * 55)

# Separate features and target
X = df[['attendance', 'assignment', 'quiz', 'mid', 'study_hours']]
y = df['result']

print(f"\n✅ Features (X): {list(X.columns)}")
print(f"✅ Target  (y): 'result'  — unique values: {sorted(y.unique())}")

# Check for missing values
missing = X.isnull().sum().sum()
print(f"\n🔍 Missing values in features: {missing}")
if missing > 0:
    X = X.fillna(X.median())
    print("   → Filled with column medians.")

# Train / test split (80 / 20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n✅ Training set : {X_train.shape[0]} samples")
print(f"✅ Testing  set : {X_test.shape[0]} samples")

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("\n✅ StandardScaler applied.")
print("\n📌 Why scaling is required in ANN:")
print("   ANNs use gradient-based optimization.")
print("   Features on different scales (e.g., 0–15 vs 0–100) make")
print("   gradients unbalanced → slow or failed convergence.")
print("   Scaling brings all features to mean=0, std=1 → stable training.")

# ═══════════════════════════════════════════════
# TASK 4 – BUILD ANN MODEL
# ═══════════════════════════════════════════════
print("\n" + "=" * 55)
print("  TASK 4: BUILD ANN MODEL")
print("=" * 55)

"""
Architecture:
  Input layer  : 5 neurons (one per feature)
  Hidden layer 1: 64 neurons, ReLU
  Hidden layer 2: 32 neurons, ReLU
  Output layer : 1 neuron (binary classification via sigmoid internally)
"""

model = MLPClassifier(
    hidden_layer_sizes=(64, 32),   # Two hidden layers
    activation='relu',             # ReLU activation
    solver='adam',                 # Adam optimiser
    max_iter=500,                  # Max training epochs
    random_state=42,
    verbose=True,                  # Show training progress
    early_stopping=True,           # Stop if val loss stops improving
    validation_fraction=0.1,
    n_iter_no_change=20
)

print("\n📌 ANN Architecture:")
print("   Input  Layer : 5 neurons (attendance, assignment, quiz, mid, study_hours)")
print("   Hidden Layer 1: 64 neurons — activation: ReLU")
print("   Hidden Layer 2: 32 neurons — activation: ReLU")
print("   Output Layer : 1 class    — sigmoid (binary cross-entropy)")

print("\n📌 Key concepts:")
print("   Neurons          : Basic units; compute weighted sum + activation.")
print("   Activation fn    : Introduces non-linearity (ReLU → max(0,x)).")
print("   Hidden layers    : Extract abstract patterns from input data.")

# ═══════════════════════════════════════════════
# TASK 5 – TRAIN THE MODEL
# ═══════════════════════════════════════════════
print("\n" + "=" * 55)
print("  TASK 5: TRAIN THE MODEL")
print("=" * 55)

print("\n🚀 Training started …\n")
model.fit(X_train_scaled, y_train)

print(f"\n✅ Training complete!")
print(f"   Iterations (epochs) run : {model.n_iter_}")
print(f"   Final training loss     : {model.loss_:.4f}")
print(f"   Converged               : {model.n_iter_ < model.max_iter}")

# ═══════════════════════════════════════════════
# TASK 6 – EVALUATE MODEL
# ═══════════════════════════════════════════════
print("\n" + "=" * 55)
print("  TASK 6: EVALUATE MODEL")
print("=" * 55)

y_pred = model.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
cm  = confusion_matrix(y_test, y_pred)
cr  = classification_report(y_test, y_pred, target_names=['Fail (0)', 'Pass (1)'])

print(f"\n✅ Accuracy : {acc * 100:.2f}%")
print("\n📌 Confusion Matrix:")
print(cm)
print("\n📌 Classification Report:")
print(cr)

print("📌 Interpretation:")
print(f"   True Negatives  (TN) : {cm[0][0]}  — Correctly predicted Fail")
print(f"   False Positives (FP) : {cm[0][1]}  — Fail predicted as Pass")
print(f"   False Negatives (FN) : {cm[1][0]}  — Pass predicted as Fail")
print(f"   True Positives  (TP) : {cm[1][1]}  — Correctly predicted Pass")

# Plot confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Fail', 'Pass'],
            yticklabels=['Fail', 'Pass'], ax=axes[0])
axes[0].set_title('Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# Loss curve
axes[1].plot(model.loss_curve_, label='Training Loss', color='blue')
if hasattr(model, 'validation_scores_'):
    axes[1].plot(
        [1 - s for s in model.validation_scores_],
        label='Validation Loss', color='orange', linestyle='--'
    )
axes[1].set_title('Loss Curve During Training')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('training_results.png', dpi=150)
print("\n📊 Plot saved → training_results.png")
plt.show()

# ═══════════════════════════════════════════════
# TASK 8 – SAVE MODEL & SCALER
# ═══════════════════════════════════════════════
print("\n" + "=" * 55)
print("  TASK 8: SAVE MODEL & SCALER")
print("=" * 55)

joblib.dump(model,  'model.joblib')
joblib.dump(scaler, 'scaler.joblib')

print("\n✅ model.joblib  saved.")
print("✅ scaler.joblib saved.")
print("\n📌 Why save BOTH?")
print("   The scaler normalises raw inputs before the model sees them.")
print("   Without the SAME scaler, new inputs won't match the scale used")
print("   during training → wrong predictions.")

print("\n🎉 Training pipeline complete!\n")
