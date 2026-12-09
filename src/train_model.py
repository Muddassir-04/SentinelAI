
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# --------------------------------------------------
# 1. DEFINE PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "network_activity.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. LOAD THE DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("SENTINELAI - ISOLATION FOREST MODEL TRAINING")
print("=" * 60)

print("\nDataset shape:", df.shape)


# --------------------------------------------------
# 3. SELECT MODEL FEATURES
# --------------------------------------------------

FEATURES = [
    "request_count",
    "unique_endpoints",
    "failed_requests",
    "error_rate",
    "avg_request_interval",
    "unique_methods",
    "retry_count",
    "sensitive_path_hits"
]

# Separate normal and suspicious observations.
normal_df = df[df["scenario"] == "normal"].copy()

suspicious_df = df[df["scenario"] != "normal"].copy()

print("\nNormal observations:", len(normal_df))
print("Suspicious observations:", len(suspicious_df))


# --------------------------------------------------
# 4. SPLIT NORMAL DATA
# --------------------------------------------------

# 80% of normal data for training.
# 20% of normal data for validation/testing.

normal_train, normal_holdout = train_test_split(
    normal_df,
    test_size=0.20,
    random_state=42
)

normal_validation, normal_test = train_test_split(
    normal_holdout,
    test_size=0.50,
    random_state=42
)


# --------------------------------------------------
# 5. SPLIT SUSPICIOUS DATA
# --------------------------------------------------

# Keep the four suspicious scenarios represented
# proportionally in the testing dataset.

_, suspicious_test = train_test_split(
    suspicious_df,
    test_size=0.20,
    random_state=42,
    stratify=suspicious_df["scenario"]
)


# --------------------------------------------------
# 6. PREPARE FEATURES
# --------------------------------------------------

X_train = normal_train[FEATURES]

X_validation = normal_validation[FEATURES]

test_df = pd.concat(
    [normal_test, suspicious_test],
    ignore_index=True
)

X_test = test_df[FEATURES]

# Ground-truth labels are used only for evaluation.
# 0 = normal, 1 = suspicious.

y_test = (
    test_df["scenario"] != "normal"
).astype(int)


print("\nTraining records:", len(X_train))
print("Validation records:", len(X_validation))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 7. CREATE ISOLATION FOREST
# --------------------------------------------------

model = IsolationForest(
    n_estimators=200,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# 8. TRAIN THE MODEL
# --------------------------------------------------

print("\nTraining Isolation Forest...")

model.fit(X_train)

print("Model training completed!")


# --------------------------------------------------
# 9. SET THE ANOMALY THRESHOLD
# --------------------------------------------------

# Isolation Forest decision_function:
# Lower values indicate more unusual observations.

# We reverse the sign so higher scores mean
# more anomalous behaviour.

validation_scores = -model.decision_function(
    X_validation
)

# Flag approximately the most unusual 1%
# of normal validation observations.

threshold = np.percentile(
    validation_scores,
    99
)

print("\nAnomaly threshold:", round(threshold, 4))


# --------------------------------------------------
# 10. PREDICT ON TEST DATA
# --------------------------------------------------

test_scores = -model.decision_function(X_test)

# Score above threshold = anomaly.
y_pred = (test_scores > threshold).astype(int)

print("\nTesting completed!")


# --------------------------------------------------
# 11. EVALUATE MODEL PERFORMANCE
# --------------------------------------------------

precision = precision_score(y_test, y_pred, zero_division=0)

recall = recall_score(y_test, y_pred, zero_division=0)

f1 = f1_score(y_test, y_pred, zero_division=0)

roc_auc = roc_auc_score(y_test, test_scores)

print("\nMODEL PERFORMANCE")
print("-" * 40)

print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Suspicious"],
        zero_division=0
    )
)


# --------------------------------------------------
# 12. SAVE MODEL AND THRESHOLD
# --------------------------------------------------

model_path = MODEL_DIR / "isolation_forest.pkl"

joblib.dump(model, model_path)

threshold_path = MODEL_DIR / "threshold.json"

# Calculate normal behaviour baselines.
# These are the 99th percentile values from training data.

upper_limits = {
    feature: float(normal_train[feature].quantile(0.99))
    for feature in FEATURES
    if feature != "avg_request_interval"
}

# Very short intervals can also indicate unusual activity.
lower_interval_limit = float(
    normal_train["avg_request_interval"].quantile(0.01)
)

calibration = {
    "anomaly_threshold": float(threshold),

    # Reference scores from normal validation activity.
    "validation_scores": [
        float(score) for score in validation_scores
    ],

    # Individual feature baselines.
    "feature_upper_limits": upper_limits,

    "avg_request_interval_lower_limit": lower_interval_limit
}

with open(threshold_path, "w") as file:
    json.dump(calibration, file, indent=4)

print("Calibration information saved!")


# --------------------------------------------------
# 13. SAVE TEST PREDICTIONS
# --------------------------------------------------

results = test_df[
    ["user_id", "scenario"]
].copy()

results["actual_label"] = y_test.to_numpy()

results["anomaly_score"] = test_scores

results["predicted_label"] = y_pred

results["prediction"] = np.where(
    y_pred == 1,
    "Suspicious",
    "Normal"
)

results.to_csv(
    REPORT_DIR / "model_predictions.csv",
    index=False
)


# --------------------------------------------------
# 14. SAVE EVALUATION METRICS
# --------------------------------------------------

metrics = {
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "anomaly_threshold": float(threshold),
    "training_records": int(len(X_train)),
    "validation_records": int(len(X_validation)),
    "testing_records": int(len(X_test))
}

with open(REPORT_DIR / "model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)


print("\nSAVED FILES")
print("-" * 40)
print("Model:", model_path)
print("Threshold:", threshold_path)
print("Predictions:", REPORT_DIR / "model_predictions.csv")
print("Metrics:", REPORT_DIR / "model_metrics.json")

print("\nSentinelAI model training completed successfully!")
