# 🎓 Student Performance Predictor

> **DSBDA & WT Combined Mini Project** — A robust web application that predicts student academic outcomes using a machine learning model trained on synthetic data. 

![App Preview](plot_class_distribution.png) <!-- Assuming a plot or screenshot could be here -->

---

## 📚 About The Project

This project seamlessly integrates concepts from **Data Science & Big Data Analytics (DSBDA)** and **Web Technology (WT)**. Instead of using hard-coded threshold rules, it features a complete Machine Learning pipeline:
1. **DSBDA (Offline Phase):** A Python script generates a dataset, trains a Logistic Regression model, and exports the learned coefficients.
2. **WT (Online Phase):** A responsive PHP web app collects user inputs, applies the trained model's mathematics to make live predictions, and manages session history.

---

## 🔬 How DSBDA is Applied

The Data Science concepts are implemented via the `train_model.py` and `generate_notebook.py` scripts.

1. **Data Generation & Collection:** Synthesizes 500 student records with normally distributed scores for Maths, Science, English, and Attendance.
2. **Exploratory Data Analysis (EDA):** Uses Pandas, Matplotlib, and Seaborn to visualize feature distributions, class imbalances, and correlation heatmaps (available in the generated Jupyter Notebook).
3. **Data Preprocessing:** 
   - **Stratified Train-Test Split:** Ensures an 80/20 distribution representing all classes accurately.
   - **Feature Scaling:** Uses `StandardScaler` to normalize features (zero mean, unit variance) so no single subject dominates the weights.
4. **Predictive Modeling / Classification:** Trains a **Multinomial Logistic Regression** model. It learns 12 specific coefficients (4 features × 3 classes) and 3 intercepts.
5. **Model Evaluation:** Evaluates the model using Accuracy (~92%), Precision, Recall, F1-Score, and a Confusion Matrix.
6. **Model Deployment (Export):** The trained weights, biases, and scaler parameters are exported to `model_params.json` for the web app to consume.

---

## 🌐 How Web Technology (WT) is Applied

The Web Technology concepts are implemented across HTML, CSS, Vanilla JS, and PHP.

1. **HTML5 Forms & Semantic Markup:** Clean, accessible structure to accept user input (`index.html`).
2. **Client-Side Validation (JavaScript):** Ensures immediate feedback. Validates that inputs are required, numeric, integers, and within the 0–100 range before submission.
3. **Server-Side Scripting & Validation (PHP):** 
   - Re-validates data securely using `$_POST` inside `predict.php`.
   - Prevents XSS attacks by sanitizing inputs with `htmlspecialchars()`.
   - Enforces strict type casting `(int)`.
4. **Machine Learning Integration in PHP:** `predict.php` reads `model_params.json`, applies the `StandardScaler` math, computes logits, and uses the **Softmax function** to generate confidence percentages for each class.
5. **Session Management:** Uses `$_SESSION` to temporarily store the prediction results and maintain a rolling history of the last 5 predictions across page loads.
6. **Post/Redirect/Get (PRG) Pattern:** Securely redirects the user from `predict.php` to `result.php` to prevent duplicate form resubmissions on page refresh.
7. **Responsive CSS Design:** Utilizes CSS Custom Properties (tokens), flexbox layouts, and media queries for a mobile-first, academic-styled UI.

---

## 🚀 Setup & Installation (Local XAMPP)

1. Clone this repository or copy the project folder to your XAMPP htdocs directory:
   ```bash
   C:\xampp\htdocs\student-predictor\
   ```
2. Start **Apache** from the XAMPP Control Panel.
3. Open your browser and navigate to:
   ```
   http://localhost/student-predictor/index.html
   ```

*(Optional)* If you wish to retrain the ML model yourself:
1. Ensure Python 3.x is installed.
2. Install required libraries: `pip install numpy pandas scikit-learn matplotlib seaborn`
3. Run the training script: `python train_model.py`

---

## 🔄 System Architecture Flowchart

Below is the dynamic interactive flowchart detailing the end-to-end data flow between the DSBDA pipeline and the WT web application.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#e2e8f0', 'edgeLabelBackground':'#ffffff', 'tertiaryColor': '#f8fafc'}}}%%
flowchart TD
    subgraph DSBDA["🧠 DSBDA Phase (Offline Training)"]
        direction TB
        A[Synthetic Data Generation] --> B[Data Preprocessing & Scaling]
        B --> C[Train Logistic Regression Model]
        C --> D{Evaluate Accuracy}
        D -->|~92% Accuracy| E[Export model_params.json]
    end

    subgraph WT["🌐 WT Phase (Live Web App)"]
        direction TB
        F[index.html<br/>Client-Side JS Validation] -->|POST Data| G(predict.php<br/>Server-Side Validation)
        G --> H[Load model_params.json]
        H --> I[Scale Features & Compute Softmax]
        I --> J[Save to $_SESSION History]
        J -->|PRG Redirect| K[result.php<br/>Render Confidence UI]
    end

    E -.->|Provides Learned Weights| H
    K -.->|Click 'New Prediction'| F

    classDef dsbda fill:#dbeafe,stroke:#3b82f6,stroke-width:2px;
    classDef wt fill:#dcfce7,stroke:#22c55e,stroke-width:2px;
    
    class A,B,C,D,E dsbda;
    class F,G,H,I,J,K wt;
```
