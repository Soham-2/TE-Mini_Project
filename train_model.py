"""
Student Performance Predictor - Model Training Script
DSBDA Mini Project: Predictive Analytics / Classification (Unit 3/4)

This script:
1. Generates a synthetic dataset of 500 student records
2. Trains a Logistic Regression classifier (scikit-learn)
3. Evaluates accuracy, precision, recall, confusion matrix
4. Exports trained model coefficients to model_params.json for PHP usage

Run: python train_model.py
Output: model_params.json, dataset.csv, training_report.txt
"""

import numpy as np
import json
import csv
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 1: Generate Synthetic Student Dataset (DSBDA: Data Collection)
# ============================================================
np.random.seed(42)  # Reproducibility
N = 500  # Number of student records

# Generate random marks (0-100) with realistic distributions
maths      = np.clip(np.random.normal(55, 20, N), 0, 100).astype(int)
science    = np.clip(np.random.normal(55, 18, N), 0, 100).astype(int)
english    = np.clip(np.random.normal(60, 15, N), 0, 100).astype(int)
attendance = np.clip(np.random.normal(70, 18, N), 0, 100).astype(int)

# Create feature matrix
X = np.column_stack([maths, science, english, attendance])

# ============================================================
# STEP 2: Generate Labels (Ground Truth)
# ============================================================
# Labels based on academic rules (simulates historical outcomes)
# These rules define what "Pass", "Conditional Pass", "Fail" look like in real data
labels = []
for i in range(N):
    weighted_score = 0.4 * maths[i] + 0.3 * science[i] + 0.3 * english[i]
    att = attendance[i]
    
    # Add some noise to make it realistic (not perfectly separable)
    noise = np.random.normal(0, 3)
    weighted_score += noise
    
    if weighted_score >= 40 and att >= 75:
        labels.append(0)  # Pass
    elif weighted_score >= 30 and att >= 60:
        labels.append(1)  # Conditional Pass
    else:
        labels.append(2)  # Fail

y = np.array(labels)

print("=" * 60)
print("DSBDA Mini Project: Student Performance Predictor")
print("Model Training Pipeline")
print("=" * 60)

# ============================================================
# STEP 3: Save Dataset to CSV (DSBDA: Data Storage)
# ============================================================
dataset_path = os.path.join(os.path.dirname(__file__), 'dataset.csv')
with open(dataset_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['maths', 'science', 'english', 'attendance', 'result'])
    result_map = {0: 'Pass', 1: 'Conditional Pass', 2: 'Fail'}
    for i in range(N):
        writer.writerow([maths[i], science[i], english[i], attendance[i], result_map[y[i]]])

print(f"\n[1/5] Dataset generated: {N} student records saved to dataset.csv")
print(f"  - Pass: {np.sum(y == 0)}, Conditional: {np.sum(y == 1)}, Fail: {np.sum(y == 2)}")

# ============================================================
# STEP 4: Train-Test Split (DSBDA: Data Preprocessing)
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n[2/5] Train-Test Split: {len(X_train)} train / {len(X_test)} test (80/20)")

# ============================================================
# STEP 5: Feature Scaling (DSBDA: Data Preprocessing)
# ============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n[3/5] Feature Scaling Applied (StandardScaler)")
print(f"  - Means: {np.round(scaler.mean_, 2)}")
print(f"  - Stds:  {np.round(scaler.scale_, 2)}")

# ============================================================
# STEP 6: Train Logistic Regression (DSBDA: Classification Model)
# ============================================================
model = LogisticRegression(
    solver='lbfgs',              # Efficient optimizer
    max_iter=1000,               # Ensure convergence
    random_state=42
)
model.fit(X_train_scaled, y_train)

print(f"\n[4/5] Logistic Regression Model Trained")
print(f"  - Classes: {model.classes_} -> [Pass, Conditional, Fail]")
print(f"  - Coefficients shape: {model.coef_.shape}")

# ============================================================
# STEP 7: Evaluate Model (DSBDA: Model Evaluation)
# ============================================================
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n[5/5] Model Evaluation")
print(f"  - Accuracy: {accuracy * 100:.2f}%")
print(f"\nClassification Report:")
report = classification_report(y_test, y_pred, target_names=['Pass', 'Conditional', 'Fail'])
print(report)

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"              Pred:Pass  Pred:Cond  Pred:Fail")
for i, label in enumerate(['Actual:Pass ', 'Actual:Cond ', 'Actual:Fail ']):
    print(f"  {label}  {cm[i]}")

# ============================================================
# STEP 8: Export Model Parameters to JSON (for PHP)
# ============================================================
# PHP will use these learned parameters to make predictions
# Formula: z = X_scaled · coefficients^T + intercept
# Then apply softmax to get probabilities for each class

model_params = {
    "model_type": "LogisticRegression",
    "classes": ["Pass", "Conditional Pass", "Fail"],
    "accuracy": round(accuracy * 100, 2),
    "n_training_samples": len(X_train),
    "n_test_samples": len(X_test),
    "scaler": {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist()
    },
    "coefficients": model.coef_.tolist(),
    "intercepts": model.intercept_.tolist(),
    "feature_names": ["maths", "science", "english", "attendance"]
}

params_path = os.path.join(os.path.dirname(__file__), 'model_params.json')
with open(params_path, 'w') as f:
    json.dump(model_params, f, indent=2)

print(f"\n[OK] Model parameters exported to model_params.json")
print(f"   PHP will use these trained weights for predictions.")

# ============================================================
# STEP 9: Save Training Report
# ============================================================
report_path = os.path.join(os.path.dirname(__file__), 'training_report.txt')
with open(report_path, 'w') as f:
    f.write("=" * 60 + "\n")
    f.write("DSBDA Mini Project - Model Training Report\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Dataset Size: {N} students\n")
    f.write(f"Train/Test Split: {len(X_train)}/{len(X_test)} (80/20)\n")
    f.write(f"Model: Logistic Regression (multinomial, lbfgs)\n")
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
    f.write("Class Distribution:\n")
    f.write(f"  Pass: {np.sum(y == 0)}\n")
    f.write(f"  Conditional Pass: {np.sum(y == 1)}\n")
    f.write(f"  Fail: {np.sum(y == 2)}\n\n")
    f.write("Classification Report:\n")
    f.write(report + "\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm) + "\n\n")
    f.write("Feature Scaling (StandardScaler):\n")
    f.write(f"  Means: {np.round(scaler.mean_, 2)}\n")
    f.write(f"  Stds:  {np.round(scaler.scale_, 2)}\n\n")
    f.write("Model Coefficients:\n")
    for i, cls in enumerate(["Pass", "Conditional", "Fail"]):
        f.write(f"  {cls}: {np.round(model.coef_[i], 4)}, intercept: {round(model.intercept_[i], 4)}\n")

print(f"   Training report saved to training_report.txt")
print(f"\n{'=' * 60}")
print(f"Done! Copy all files to C:\\xampp\\htdocs\\student-predictor\\")
print(f"{'=' * 60}")
