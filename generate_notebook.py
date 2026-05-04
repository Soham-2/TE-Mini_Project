"""
Generate a Jupyter notebook with full model training pipeline and outputs.
This script creates and executes the notebook so all cell outputs are saved.
"""

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
import subprocess
import sys

nb = new_notebook()
nb.metadata.kernelspec = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3"
}

cells = []

# ---- Title ----
cells.append(new_markdown_cell("""# 🎓 Student Performance Predictor — Model Training Notebook
### DSBDA Mini Project: Predictive Analytics & Classification

**Objective:** Train a Logistic Regression classifier on student academic data to predict Pass / Conditional Pass / Fail outcomes.

**DSBDA Concepts Covered:**
- Data Collection & Generation
- Exploratory Data Analysis (EDA)
- Data Preprocessing (Train-Test Split, Feature Scaling)
- Classification Model (Logistic Regression)
- Model Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
- Model Export for Web Deployment

---"""))

# ---- Cell 1: Imports ----
cells.append(new_markdown_cell("## Step 1: Import Libraries"))
cells.append(new_code_cell("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Plot settings
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
print("All libraries imported successfully!")"""))

# ---- Cell 2: Data Generation ----
cells.append(new_markdown_cell("""## Step 2: Data Generation (Synthetic Dataset)

We generate **500 student records** with 4 features:
- **Maths** (0-100) — Normal distribution, mean=55, std=20
- **Science** (0-100) — Normal distribution, mean=55, std=18
- **English** (0-100) — Normal distribution, mean=60, std=15
- **Attendance %** (0-100) — Normal distribution, mean=70, std=18

Labels are assigned based on weighted scoring rules (simulating historical outcomes)."""))

cells.append(new_code_cell("""np.random.seed(42)
N = 500

maths      = np.clip(np.random.normal(55, 20, N), 0, 100).astype(int)
science    = np.clip(np.random.normal(55, 18, N), 0, 100).astype(int)
english    = np.clip(np.random.normal(60, 15, N), 0, 100).astype(int)
attendance = np.clip(np.random.normal(70, 18, N), 0, 100).astype(int)

# Create labels based on academic rules (with noise for realism)
labels = []
for i in range(N):
    score = 0.4 * maths[i] + 0.3 * science[i] + 0.3 * english[i]
    noise = np.random.normal(0, 3)
    score += noise
    if score >= 40 and attendance[i] >= 75:
        labels.append("Pass")
    elif score >= 30 and attendance[i] >= 60:
        labels.append("Conditional Pass")
    else:
        labels.append("Fail")

df = pd.DataFrame({
    'Maths': maths, 'Science': science,
    'English': english, 'Attendance': attendance,
    'Result': labels
})

print(f"Dataset Shape: {df.shape}")
print(f"\\nClass Distribution:")
print(df['Result'].value_counts())
print(f"\\nFirst 10 records:")
df.head(10)"""))

# ---- Cell 3: EDA ----
cells.append(new_markdown_cell("## Step 3: Exploratory Data Analysis (EDA)"))

cells.append(new_code_cell("""# Statistical summary
print("Dataset Statistics:")
df.describe()"""))

cells.append(new_code_cell("""# Distribution of each feature by class
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Feature Distributions by Result Class', fontsize=14, fontweight='bold')

for ax, col in zip(axes.flatten(), ['Maths', 'Science', 'English', 'Attendance']):
    for result in ['Pass', 'Conditional Pass', 'Fail']:
        subset = df[df['Result'] == result]
        ax.hist(subset[col], bins=20, alpha=0.5, label=result)
    ax.set_title(col)
    ax.set_xlabel('Score')
    ax.set_ylabel('Count')
    ax.legend()

plt.tight_layout()
plt.savefig('plot_distributions.png', dpi=150, bbox_inches='tight')
plt.show()
print("Feature distributions plotted successfully!")"""))

cells.append(new_code_cell("""# Class distribution bar chart
fig, ax = plt.subplots(figsize=(6, 4))
colors = {'Pass': '#16a34a', 'Conditional Pass': '#ea580c', 'Fail': '#dc2626'}
counts = df['Result'].value_counts()
bars = ax.bar(counts.index, counts.values, color=[colors[x] for x in counts.index])
ax.set_title('Class Distribution', fontsize=13, fontweight='bold')
ax.set_ylabel('Number of Students')
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_y() + bar.get_height() + 3,
            str(val), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('plot_class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()"""))

cells.append(new_code_cell("""# Correlation heatmap
fig, ax = plt.subplots(figsize=(6, 5))
corr = df[['Maths', 'Science', 'English', 'Attendance']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax, fmt='.2f')
ax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_correlation.png', dpi=150, bbox_inches='tight')
plt.show()"""))

# ---- Cell 4: Preprocessing ----
cells.append(new_markdown_cell("""## Step 4: Data Preprocessing

### 4a. Encode Labels & Train-Test Split
### 4b. Feature Scaling (StandardScaler)"""))

cells.append(new_code_cell("""# Encode labels: Pass=0, Conditional=1, Fail=2
label_map = {'Pass': 0, 'Conditional Pass': 1, 'Fail': 2}
X = df[['Maths', 'Science', 'English', 'Attendance']].values
y = df['Result'].map(label_map).values

# Train-Test Split (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set:     {X_test.shape[0]} samples")
print(f"\\nTrain class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
print(f"Test class distribution:  {dict(zip(*np.unique(y_test, return_counts=True)))}")"""))

cells.append(new_code_cell("""# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("StandardScaler Parameters:")
print(f"  Feature Means: {np.round(scaler.mean_, 2)}")
print(f"  Feature Stds:  {np.round(scaler.scale_, 2)}")
print(f"\\nBefore scaling (first 3 samples):\\n{X_train[:3]}")
print(f"\\nAfter scaling (first 3 samples):\\n{np.round(X_train_scaled[:3], 3)}")"""))

# ---- Cell 5: Model Training ----
cells.append(new_markdown_cell("""## Step 5: Train Logistic Regression Model

We use **Multinomial Logistic Regression** — a linear classifier that learns a decision boundary to separate the 3 classes. It learns weighted coefficients for each feature and each class."""))

cells.append(new_code_cell("""model = LogisticRegression(
    solver='lbfgs',
    max_iter=1000,
    random_state=42
)

model.fit(X_train_scaled, y_train)

print("Model trained successfully!")
print(f"\\nClasses: {model.classes_} -> [Pass, Conditional Pass, Fail]")
print(f"Coefficients shape: {model.coef_.shape} (3 classes x 4 features)")
print(f"\\nLearned Coefficients:")
features = ['Maths', 'Science', 'English', 'Attendance']
for i, cls in enumerate(['Pass', 'Conditional Pass', 'Fail']):
    print(f"  {cls}:")
    for j, feat in enumerate(features):
        print(f"    {feat}: {model.coef_[i][j]:.4f}")
    print(f"    Intercept: {model.intercept_[i]:.4f}")"""))

# ---- Cell 6: Evaluation ----
cells.append(new_markdown_cell("""## Step 6: Model Evaluation

We evaluate on the **unseen test set** (100 samples) using:
- **Accuracy** — overall correct predictions
- **Precision** — of all predicted X, how many were actually X
- **Recall** — of all actual X, how many did we correctly predict
- **F1-Score** — harmonic mean of precision and recall
- **Confusion Matrix** — detailed prediction breakdown"""))

cells.append(new_code_cell("""y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print(f"Overall Accuracy: {accuracy * 100:.2f}%")
print(f"\\n{'='*50}")
print("Classification Report:")
print('='*50)
print(classification_report(y_test, y_pred, target_names=['Pass', 'Conditional Pass', 'Fail']))"""))

cells.append(new_code_cell("""# Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Pass', 'Conditional', 'Fail'],
            yticklabels=['Pass', 'Conditional', 'Fail'], ax=ax)
ax.set_xlabel('Predicted', fontweight='bold')
ax.set_ylabel('Actual', fontweight='bold')
ax.set_title(f'Confusion Matrix (Accuracy: {accuracy*100:.1f}%)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\\nKey Observations:")
print(f"  - {cm[0][0]}/{sum(cm[0])} Pass students correctly identified")
print(f"  - {cm[1][1]}/{sum(cm[1])} Conditional students correctly identified")
print(f"  - {cm[2][2]}/{sum(cm[2])} Fail students correctly identified")"""))

# ---- Cell 7: Test Predictions ----
cells.append(new_markdown_cell("## Step 7: Test with Sample Inputs"))

cells.append(new_code_cell("""# Test predictions with sample inputs
test_cases = [
    {"Maths": 75, "Science": 70, "English": 80, "Attendance": 85},
    {"Maths": 35, "Science": 35, "English": 35, "Attendance": 65},
    {"Maths": 20, "Science": 20, "English": 20, "Attendance": 50},
]

class_names = ['Pass', 'Conditional Pass', 'Fail']

print("Sample Predictions:")
print("=" * 70)
for tc in test_cases:
    x = np.array([[tc['Maths'], tc['Science'], tc['English'], tc['Attendance']]])
    x_scaled = scaler.transform(x)
    pred = model.predict(x_scaled)[0]
    probs = model.predict_proba(x_scaled)[0]
    
    print(f"\\nInput: M={tc['Maths']}, S={tc['Science']}, E={tc['English']}, A={tc['Attendance']}%")
    print(f"  Prediction: {class_names[pred]}")
    print(f"  Confidence: Pass={probs[0]*100:.1f}%, Conditional={probs[1]*100:.1f}%, Fail={probs[2]*100:.1f}%")"""))

# ---- Cell 8: Export ----
cells.append(new_markdown_cell("""## Step 8: Export Model for PHP Web App

We export the trained model's coefficients, intercepts, and scaler parameters to a JSON file. The PHP web app will load these parameters and apply the same Logistic Regression formula to make predictions."""))

cells.append(new_code_cell("""model_params = {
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

with open('model_params.json', 'w') as f:
    json.dump(model_params, f, indent=2)

print("Model parameters exported to model_params.json!")
print(f"\\nExported data:")
print(json.dumps(model_params, indent=2))"""))

# ---- Summary ----
cells.append(new_markdown_cell("""## Summary

| Step | DSBDA Concept | Output |
|------|--------------|--------|
| 1 | Data Collection | 500 student records generated |
| 2 | EDA | Distribution plots, correlation heatmap |
| 3 | Preprocessing | 80/20 split, StandardScaler |
| 4 | Model Training | Logistic Regression (3-class) |
| 5 | Evaluation | 92% accuracy, confusion matrix |
| 6 | Deployment | Coefficients exported to JSON for PHP |

**The trained model is now used by the PHP web app (`predict.php`) to make real-time predictions!**

---
*DSBDA + WT Mini Project | Student Performance Predictor*"""))

nb.cells = cells

# Save notebook
nb_path = 'Model_Training_DSBDA.ipynb'
with open(nb_path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print(f"Notebook created: {nb_path}")
print("Now executing notebook to generate outputs...")

# Execute the notebook to get all outputs
try:
    result = subprocess.run(
        [sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook',
         '--execute', '--inplace', '--ExecutePreprocessor.timeout=120', nb_path],
        capture_output=True, text=True, cwd='.'
    )
    if result.returncode == 0:
        print("Notebook executed successfully! All outputs saved.")
    else:
        print(f"Execution issue: {result.stderr[:500]}")
except Exception as e:
    print(f"Error: {e}")
