<?php
/**
 * Student Performance Predictor - Result Page
 * Shows prediction result with ML model confidence scores.
 */

session_start();

// Handle session reset
if (isset($_GET['reset'])) {
    session_destroy();
    header("Location: index.html");
    exit;
}

if (!isset($_SESSION['current'])) {
    header("Location: index.html");
    exit;
}

$current = $_SESSION['current'];
$history = isset($_SESSION['history']) ? $_SESSION['history'] : [];
$probs   = isset($current['probabilities']) ? $current['probabilities'] : null;

$resultClass = 'fail';
$resultIcon  = '&#10060;';
if ($current['result'] === 'Pass') {
    $resultClass = 'pass';
    $resultIcon  = '&#9989;';
} elseif ($current['result'] === 'Conditional Pass') {
    $resultClass = 'conditional';
    $resultIcon  = '&#9888;&#65039;';
}
?>
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="description" content="Prediction result - Student Performance Predictor">
  <title>Result - Student Performance Predictor</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>

  <div class="container">

    <header class="header">
      <span class="header__icon">&#127891;</span>
      <h1 class="header__title">Prediction Result</h1>
      <p class="header__subtitle">Logistic Regression Classification Output</p>
    </header>

    <!-- Current Prediction Result -->
    <div class="card result-card result--<?php echo $resultClass; ?>">
      <div class="result-card__status"><?php echo $resultIcon; ?></div>
      <div class="result-card__label"><?php echo htmlspecialchars($current['result']); ?></div>
      <div class="result-card__score">Weighted Score: <strong><?php echo htmlspecialchars($current['score']); ?></strong> / 100</div>

      <?php if ($probs): ?>
      <!-- ML Model Confidence (DSBDA: Softmax Probabilities) -->
      <div class="breakdown">
        <h3 class="breakdown__title">&#129302; Model Confidence (Logistic Regression)</h3>
        <ul class="breakdown__list">
          <?php foreach ($probs as $class => $prob): ?>
            <li class="breakdown__item">
              <span><?php echo htmlspecialchars($class); ?></span>
              <span>
                <span class="confidence-bar" style="display:inline-block;width:<?php echo min($prob, 100); ?>px;height:8px;background:<?php
                  echo $class === 'Pass' ? '#16a34a' : ($class === 'Conditional Pass' ? '#ea580c' : '#dc2626');
                ?>;border-radius:4px;margin-right:6px;vertical-align:middle;"></span>
                <?php echo $prob; ?>%
              </span>
            </li>
          <?php endforeach; ?>
        </ul>
        <?php if (isset($current['model_accuracy'])): ?>
          <p style="font-size:0.78rem;color:#6b7280;margin-top:0.5rem;text-align:right;">
            Model Accuracy: <?php echo htmlspecialchars($current['model_accuracy']); ?>%
          </p>
        <?php endif; ?>
      </div>
      <?php endif; ?>

      <!-- Input Breakdown -->
      <div class="breakdown">
        <h3 class="breakdown__title">&#128202; Input Breakdown</h3>
        <ul class="breakdown__list">
          <li class="breakdown__item">
            <span>Maths (x0.4)</span>
            <span><?php echo htmlspecialchars($current['maths']); ?></span>
          </li>
          <li class="breakdown__item">
            <span>Science (x0.3)</span>
            <span><?php echo htmlspecialchars($current['science']); ?></span>
          </li>
          <li class="breakdown__item">
            <span>English (x0.3)</span>
            <span><?php echo htmlspecialchars($current['english']); ?></span>
          </li>
          <li class="breakdown__item">
            <span>Attendance %</span>
            <span><?php echo htmlspecialchars($current['attendance']); ?>%</span>
          </li>
        </ul>
      </div>
    </div>

    <!-- Action Buttons -->
    <div class="actions">
      <a href="index.html" class="btn btn-primary" id="back-btn">&#128221; New Prediction</a>
      <a href="result.php?reset=1" class="btn btn-secondary" id="reset-btn">&#128465; Clear History</a>
    </div>

    <!-- Prediction History -->
    <div class="card history">
      <h2 class="history__title">&#128220; Prediction History <span style="font-weight:400;font-size:0.85rem;color:#6b7280;">(Last 5)</span></h2>

      <?php if (empty($history)): ?>
        <div class="empty-state">No predictions yet.</div>
      <?php else: ?>
        <div class="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Timestamp</th>
                <th>Score</th>
                <th>Result</th>
              </tr>
            </thead>
            <tbody>
              <?php foreach (array_reverse($history) as $i => $entry): ?>
                <?php
                  $badgeClass = 'fail';
                  if ($entry['result'] === 'Pass') $badgeClass = 'pass';
                  elseif ($entry['result'] === 'Conditional Pass') $badgeClass = 'conditional';
                ?>
                <tr>
                  <td><?php echo $i + 1; ?></td>
                  <td><?php echo htmlspecialchars($entry['time']); ?></td>
                  <td><?php echo htmlspecialchars($entry['score']); ?></td>
                  <td><span class="badge badge--<?php echo $badgeClass; ?>"><?php echo htmlspecialchars($entry['result']); ?></span></td>
                </tr>
              <?php endforeach; ?>
            </tbody>
          </table>
        </div>
      <?php endif; ?>
    </div>

    <footer class="footer">
      <p>Student Performance Predictor &copy; 2026 &mdash; DSBDA &amp; WT Mini Project</p>
    </footer>

  </div>

</body>
</html>