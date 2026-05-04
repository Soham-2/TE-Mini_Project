# 🎓 Student Performance Predictor — Complete Project Explanation

## 📁 Project Structure

```
student-predictor/
│
│── train_model.py        ← DSBDA: ML training pipeline (Python + scikit-learn)
│── dataset.csv           ← DSBDA: Generated synthetic dataset (500 records)
│── model_params.json     ← DSBDA: Exported trained model weights
│── training_report.txt   ← DSBDA: Accuracy, confusion matrix, classification report
│
│── index.html            ← WT: Input form + client-side JS validation
│── predict.php           ← BRIDGE: Loads ML model + PHP session handling
│── result.php            ← WT: Displays result + session history
│── style.css             ← WT: Responsive CSS styling
│
└── README.md             ← Documentation & setup guide
```

---

## 🔄 How the Entire System Works (End-to-End Flow)

```mermaid
flowchart LR
    A["train_model.py<br/>(Python)"] -->|"Exports weights"| B["model_params.json"]
    C["index.html<br/>(Form)"] -->|"POST data"| D["predict.php"]
    B -->|"Loads weights"| D
    D -->|"Stores in $_SESSION"| E["result.php<br/>(Display)"]
    E -->|"Back to form"| C
```

**Two separate phases:**

| Phase | When it runs | What it does |
|-------|-------------|-------------|
| **Training Phase** (DSBDA) | Once, before deployment | Python trains the model, exports coefficients |
| **Prediction Phase** (WT) | Every time user submits form | PHP loads coefficients, predicts, shows result |

---

## 🧠 DSBDA Concepts Applied

All DSBDA concepts are implemented in [train_model.py](file:///c:/Users/soham/Desktop/Mini%20Project/student-predictor/train_model.py) and consumed by [predict.php](file:///c:/Users/soham/Desktop/Mini%20Project/student-predictor/predict.php).

### 1. Data Collection & Generation (Unit 2)
```python
# 500 synthetic student records with realistic distributions
maths      = np.clip(np.random.normal(55, 20, N), 0, 100)
science    = np.clip(np.random.normal(55, 18, N), 0, 100)
english    = np.clip(np.random.normal(60, 15, N), 0, 100)
attendance = np.clip(np.random.normal(70, 18, N), 0, 100)
```
- Uses **normal distributions** with different means/std for each subject
- Simulates real-world student data patterns
- Saved to [dataset.csv](file:///c:/Users/soham/Desktop/Mini%20Project/student-predictor/dataset.csv) (500 rows × 5 columns)

### 2. Data Preprocessing (Unit 2/3)

**a) Train-Test Split (80/20):**
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```
- 400 records for training, 100 for testing
- `stratify=y` ensures each class is proportionally represented in both sets

**b) Feature Scaling (StandardScaler):**
```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
```
- Normalizes features to zero mean and unit variance
- Formula: `x_scaled = (x - mean) / std`
- Prevents features with larger ranges from dominating the model

### 3. Classification Model — Logistic Regression (Unit 3/4)
```python
model = LogisticRegression(solver='lbfgs', max_iter=1000)
model.fit(X_train_scaled, y_train)
```
- **Multinomial Logistic Regression** for 3-class classification
- Uses `lbfgs` optimizer (efficient for small datasets)
- Learns **12 coefficients** (4 features × 3 classes) + 3 intercepts

> [!IMPORTANT]
> This is a **real trained ML model**, not hardcoded rules. The coefficients are learned from data.

### 4. Model Evaluation (Unit 4)

From [training_report.txt](file:///c:/Users/soham/Desktop/Mini%20Project/student-predictor/training_report.txt):

| Metric | Pass | Conditional | Fail |
|--------|------|-------------|------|
| **Precision** | 0.97 | 0.83 | 1.00 |
| **Recall** | 0.84 | 0.97 | 0.96 |
| **F1-Score** | 0.90 | 0.90 | 0.98 |
| **Overall Accuracy** | **92%** | | |

**Confusion Matrix:**
```
              Predicted
              Pass  Cond  Fail
Actual Pass    32     6     0
Actual Cond     1    35     0
Actual Fail     0     1    25
```

### 5. Model Export & Deployment (Unit 4)
```python
model_params = {
    "coefficients": model.coef_.tolist(),    # Learned weights
    "intercepts": model.intercept_.tolist(),  # Learned biases
    "scaler": {"mean": ..., "scale": ...},   # Scaling params
}
```
Saved to [model_params.json](file:///c:/Users/soham/Desktop/Mini%20Project/student-predictor/model_params.json) — this is how the trained model travels from Python → PHP.

### 6. Prediction in PHP (Logistic Regression Math)

In [predict.php](file:///c:/Users/soham/Desktop/Mini%20Project/student-predictor/predict.php), the trained model is applied:

```
Step 1: Scale inputs     →  x_scaled = (x - mean) / std
Step 2: Compute logits   →  z_k = Σ(coeff_k[i] × x_scaled[i]) + intercept_k
Step 3: Softmax          →  P(class_k) = exp(z_k) / Σ exp(z_j)
Step 4: Predict          →  class = argmax(P)
```

---

## 🌐 WT (Web Technology) Concepts Applied

### 1. HTML Forms & Semantic Markup (Unit 3)

In [index.html](file:///c:/Users/soham/Desktop/Mini%20Project/student-predictor/index.html):
```html
<form id="prediction-form" action="predict.php" method="POST" novalidate>
    <input type="number" id="maths" name="maths" min="0" max="100" required>
    <!-- ... more fields ... -->
    <button type="submit">Predict Performance</button>
</form>
```
- `method="POST"` — sends data securely in request body (not URL)
- `novalidate` — disables browser default validation (we use custom JS)
- Semantic HTML5: `<header>`, `<footer>`, `<form>`, `<label>`

### 2. Client-Side Validation — JavaScript (Unit 3)

```javascript
function validateField(fieldId) {
    const value = input.value.trim();
    const isValid = value !== '' &&
                     !isNaN(value) &&
                     Number(value) >= 0 &&
                     Number(value) <= 100 &&
                     Number.isInteger(Number(value));
    // Show/hide error messages
}
```
- Validates on `blur` (when user leaves field) and on `submit`
- Checks: required, numeric, integer, range 0-100
- Shows inline error messages with `.error-text` class

### 3. Server-Side Scripting — PHP (Unit 3)

In [predict.php](file:///c:/Users/soham/Desktop/Mini%20Project/student-predictor/predict.php):
```php
// $_POST handling
$maths = validateInput('maths');

function validateInput($name) {
    $raw = htmlspecialchars(trim($_POST[$name]), ENT_QUOTES, 'UTF-8');  // XSS prevention
    $val = (int) $raw;  // Type casting
    return ($val >= 0 && $val <= 100) ? $val : false;
}
```
- **Double validation**: JS validates client-side, PHP re-validates server-side
- `htmlspecialchars()` — prevents Cross-Site Scripting (XSS)
- `(int)` type casting — ensures numeric data

### 4. Session Management — `$_SESSION` (Unit 4)

```php
session_start();

// Store current prediction
$_SESSION['current'] = [
    'maths' => $maths, 'result' => $result,
    'probabilities' => [...], 'model_accuracy' => 92.0
];

// Append to history (last 5 only)
$_SESSION['history'][] = ['time' => date('Y-m-d H:i:s'), ...];
$_SESSION['history'] = array_slice($_SESSION['history'], -5);
```
- Session persists data across page navigations (form → result → back)
- History survives page refreshes (stored server-side)
- Capped at 5 entries using `array_slice`
- Can be cleared via `?reset=1` (calls `session_destroy()`)

### 5. PRG Pattern — Post/Redirect/Get (Unit 3)

```php
// In predict.php: after processing, redirect (don't render directly)
header("Location: result.php");
exit;
```
- Prevents "resubmit form?" warning on browser refresh
- Standard WT pattern for form handling

### 6. Responsive CSS (Unit 2/3)

In [style.css](file:///c:/Users/soham/Desktop/Mini%20Project/student-predictor/style.css):
```css
@media (max-width: 480px) {
    .card { padding: 1.5rem 1.25rem; }
    .actions { flex-direction: column; }
    .actions .btn { width: 100%; }
}
```
- CSS Custom Properties (design tokens) for consistency
- Mobile-first responsive design
- Color-coded results: green (Pass), orange (Conditional), red (Fail)

---

## 📊 Summary: Concept Mapping Table

| # | Concept | Subject | Unit | File | Implementation |
|---|---------|---------|------|------|----------------|
| 1 | Data Generation | DSBDA | 2 | train_model.py | 500 records with normal distributions |
| 2 | Train-Test Split | DSBDA | 3 | train_model.py | 80/20 stratified split |
| 3 | Feature Scaling | DSBDA | 3 | train_model.py | StandardScaler (zero mean, unit variance) |
| 4 | Classification Model | DSBDA | 3/4 | train_model.py | Logistic Regression (multinomial) |
| 5 | Model Evaluation | DSBDA | 4 | training_report.txt | Accuracy, Precision, Recall, F1, Confusion Matrix |
| 6 | Model Export | DSBDA | 4 | model_params.json | Coefficients + scaler as JSON |
| 7 | HTML Forms | WT | 3 | index.html | POST form with 4 input fields |
| 8 | JS Validation | WT | 3 | index.html | Client-side range/type checking |
| 9 | PHP `$_POST` | WT | 3 | predict.php | Server-side validation + sanitization |
| 10 | PHP Sessions | WT | 4 | predict.php, result.php | `$_SESSION` for history (last 5) |
| 11 | PRG Pattern | WT | 3 | predict.php | Post → Redirect → Get |
| 12 | Responsive CSS | WT | 2/3 | style.css | Mobile-friendly layout |
| 13 | XSS Prevention | WT | 4 | predict.php | `htmlspecialchars()` on all outputs |

---

> [!TIP]
> **For your viva:** The key differentiator is that this project has a **real ML pipeline**. The Python script trains a Logistic Regression model on data, and the PHP app uses the **learned coefficients** (not hardcoded rules) to make predictions via softmax probabilities. This is exactly how production ML systems work — train offline, deploy weights online.
