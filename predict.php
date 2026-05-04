<?php
/**
 * Student Performance Predictor - Prediction Engine
 * Subjects: DSBDA (Logistic Regression Classification) + WT (Session Management)
 *
 * This file uses TRAINED model parameters (from train_model.py) to make predictions.
 * The model is a Logistic Regression classifier trained on 500 synthetic student records.
 * Coefficients and scaler parameters are loaded from model_params.json.
 */

session_start();

// Only accept POST
if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
    header("Location: index.html");
    exit;
}

// --- Server-Side Validation & Sanitization (WT) ---
function validateInput($name) {
    if (!isset($_POST[$name]) || trim($_POST[$name]) === '') return false;
    $raw = htmlspecialchars(trim($_POST[$name]), ENT_QUOTES, 'UTF-8');
    if (!is_numeric($raw)) return false;
    $val = (int) $raw;
    return ($val >= 0 && $val <= 100) ? $val : false;
}

$maths      = validateInput('maths');
$science    = validateInput('science');
$english    = validateInput('english');
$attendance = validateInput('attendance');

if ($maths === false || $science === false || $english === false || $attendance === false) {
    $_SESSION['error'] = 'All fields are required and must be whole numbers between 0 and 100.';
    header("Location: index.html?error=" . urlencode($_SESSION['error']));
    exit;
}

// --- DSBDA: Load Trained Logistic Regression Model ---
$modelPath = __DIR__ . '/model_params.json';
if (!file_exists($modelPath)) {
    $_SESSION['error'] = 'Model not found. Please run train_model.py first.';
    header("Location: index.html?error=" . urlencode($_SESSION['error']));
    exit;
}

$model = json_decode(file_get_contents($modelPath), true);
if (!$model) {
    $_SESSION['error'] = 'Failed to load model parameters.';
    header("Location: index.html?error=" . urlencode($_SESSION['error']));
    exit;
}

// --- DSBDA: Feature Scaling (StandardScaler) ---
// Apply the same scaling used during training: x_scaled = (x - mean) / scale
$features = [$maths, $science, $english, $attendance];
$scaledFeatures = [];
for ($i = 0; $i < 4; $i++) {
    $scaledFeatures[$i] = ($features[$i] - $model['scaler']['mean'][$i]) / $model['scaler']['scale'][$i];
}

// --- DSBDA: Logistic Regression Prediction ---
// Compute logits: z_k = sum(coeff_k[i] * x_scaled[i]) + intercept_k for each class
$logits = [];
$numClasses = count($model['classes']);
for ($k = 0; $k < $numClasses; $k++) {
    $z = $model['intercepts'][$k];
    for ($i = 0; $i < 4; $i++) {
        $z += $model['coefficients'][$k][$i] * $scaledFeatures[$i];
    }
    $logits[$k] = $z;
}

// Softmax: convert logits to probabilities
// P(class_k) = exp(z_k) / sum(exp(z_j)) for all j
$maxLogit = max($logits); // numerical stability
$expSum = 0;
$expLogits = [];
for ($k = 0; $k < $numClasses; $k++) {
    $expLogits[$k] = exp($logits[$k] - $maxLogit);
    $expSum += $expLogits[$k];
}

$probabilities = [];
for ($k = 0; $k < $numClasses; $k++) {
    $probabilities[$k] = round($expLogits[$k] / $expSum * 100, 2);
}

// Predicted class = class with highest probability
$predictedIndex = array_keys($logits, max($logits))[0];
$result = $model['classes'][$predictedIndex];

// Weighted score for display purposes
$score = (0.4 * $maths) + (0.3 * $science) + (0.3 * $english);

// --- WT: Session Storage ---
$_SESSION['current'] = [
    'maths' => $maths, 'science' => $science,
    'english' => $english, 'attendance' => $attendance,
    'score' => round($score, 2), 'result' => $result,
    'probabilities' => [
        'Pass' => $probabilities[0],
        'Conditional Pass' => $probabilities[1],
        'Fail' => $probabilities[2]
    ],
    'model_accuracy' => $model['accuracy']
];

if (!isset($_SESSION['history'])) $_SESSION['history'] = [];
$_SESSION['history'][] = [
    'time' => date('Y-m-d H:i:s'),
    'score' => round($score, 2),
    'result' => $result
];
$_SESSION['history'] = array_slice($_SESSION['history'], -5);
unset($_SESSION['error']);

// PRG redirect
header("Location: result.php");
exit;
?>
