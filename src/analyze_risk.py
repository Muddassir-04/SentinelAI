
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "network_activity.csv"
MODEL_PATH = ROOT_DIR / "models" / "isolation_forest.pkl"
CONFIG_PATH = ROOT_DIR / "models" / "threshold.json"

REPORT_DIR = ROOT_DIR / "reports"
OUTPUT_PATH = REPORT_DIR / "risk_analysis.csv"

REPORT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. LOAD MODEL AND CALIBRATION
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

threshold = config["anomaly_threshold"]

reference_scores = np.array(
    config["validation_scores"],
    dtype=float
)

upper_limits = config["feature_upper_limits"]

lower_interval_limit = config[
    "avg_request_interval_lower_limit"
]


# --------------------------------------------------
# 3. LOAD ACTIVITY DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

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

X = df[FEATURES]


# --------------------------------------------------
# 4. CALCULATE ANOMALY SCORES
# --------------------------------------------------

# Higher anomaly score means more unusual behaviour.
anomaly_scores = -model.decision_function(X)

# Apply the calibrated detection threshold.
# 0 = Normal
# 1 = Suspicious
predictions = (anomaly_scores > threshold).astype(int)


# --------------------------------------------------
# 5. CALCULATE RISK SCORES
# --------------------------------------------------

# Calculate the spread of normal validation scores.
# A minimum value prevents division by zero.

score_scale = max(
    float(np.std(reference_scores)),
    0.000001
)

# Calculate the standardised distance from
# the anomaly detection threshold.

distance = (
    anomaly_scores - threshold
) / score_scale

# Map normal and suspicious observations
# into different risk-score ranges.
#
# Normal:     0 - 39.99
# Suspicious: 40 - 100

risk_scores = np.where(
    predictions == 1,
    40 + 60 * np.tanh(
        np.maximum(distance, 0) / 3
    ),
    40 * np.exp(
        np.minimum(distance, 0)
    )
)

# Ensure risk scores remain consistent
# with model predictions.

risk_scores = np.where(
    predictions == 1,
    np.maximum(risk_scores, 40),
    np.minimum(risk_scores, 39.99)
)

# Keep all scores between 0 and 100
# and round to two decimal places.

risk_scores = np.round(
    np.clip(risk_scores, 0, 100),
    2
)


# --------------------------------------------------
# 6. GENERATE BEHAVIOURAL EXPLANATIONS
# --------------------------------------------------

def explain_activity(row, is_anomaly):

    reasons = []

    if row["request_count"] > upper_limits["request_count"]:
        reasons.append(
            "Unusually high request volume"
        )

    if row["unique_endpoints"] > upper_limits["unique_endpoints"]:
        reasons.append(
            "Unusually broad endpoint access"
        )

    if row["failed_requests"] > upper_limits["failed_requests"]:
        reasons.append(
            "High number of failed requests"
        )

    if row["error_rate"] > upper_limits["error_rate"]:
        reasons.append(
            "High request failure rate"
        )

    if row["unique_methods"] > upper_limits["unique_methods"]:
        reasons.append(
            "Unusually diverse HTTP methods"
        )

    if row["retry_count"] > upper_limits["retry_count"]:
        reasons.append(
            "Unusually high retry activity"
        )

    if row["sensitive_path_hits"] > upper_limits["sensitive_path_hits"]:
        reasons.append(
            "Elevated sensitive-path access"
        )

    if row["avg_request_interval"] < lower_interval_limit:
        reasons.append(
            "Unusually short request intervals"
        )

    if not reasons and is_anomaly:
        reasons.append(
            "Multivariate anomaly detected; "
            "no individual feature crossed its baseline"
        )

    if not reasons:
        reasons.append(
            "No individual behavioural warning detected"
        )

    return "; ".join(reasons)


# --------------------------------------------------
# 7. ASSIGN RISK LEVELS
# --------------------------------------------------

def assign_risk_level(score):

    if score >= 70:
        return "High"

    elif score >= 40:
        return "Medium"

    return "Low"


# --------------------------------------------------
# 8. BUILD RESULTS
# --------------------------------------------------

results = df[
    ["user_id", "scenario"]
].copy()

results["anomaly_score"] = anomaly_scores

results["risk_score"] = risk_scores

results["risk_level"] = [
    assign_risk_level(score)
    for score in risk_scores
]

results["prediction"] = np.where(
    predictions == 1,
    "Suspicious",
    "Normal"
)

results["explanation"] = [
    explain_activity(row, bool(prediction))
    for (_, row), prediction in zip(
        df.iterrows(),
        predictions
    )
]


# --------------------------------------------------
# 9. VALIDATE RESULTS
# --------------------------------------------------

# Verify that all risk scores are valid.

assert results["risk_score"].between(
    0, 100
).all(), "Invalid risk scores detected"

# Suspicious observations must be Medium or High.

assert results.loc[
    results["prediction"] == "Suspicious",
    "risk_level"
].isin(
    ["Medium", "High"]
).all(), "Inconsistent suspicious risk levels"

# Normal observations must be Low.

assert results.loc[
    results["prediction"] == "Normal",
    "risk_level"
].eq(
    "Low"
).all(), "Inconsistent normal risk levels"


# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

results.to_csv(
    OUTPUT_PATH,
    index=False
)


# --------------------------------------------------
# 11. DISPLAY SUMMARY
# --------------------------------------------------

print("=" * 60)
print("SENTINELAI - RISK ANALYSIS")
print("=" * 60)

print("\nTotal observations:", len(results))

print(
    "Anomaly threshold:",
    round(threshold, 4)
)

print(
    "Reference score scale:",
    round(score_scale, 4)
)

print("\nRisk-level distribution:")

print(
    results["risk_level"]
    .value_counts()
    .reindex(
        ["Low", "Medium", "High"],
        fill_value=0
    )
)

print("\nModel prediction distribution:")

print(
    results["prediction"].value_counts()
)

print("\nRisk-level and prediction comparison:")

print(
    pd.crosstab(
        results["prediction"],
        results["risk_level"]
    )
)

print("\nTop 10 suspicious observations:")

print(
    results[
        results["prediction"] == "Suspicious"
    ]
    .sort_values(
        "anomaly_score",
        ascending=False
    )[
        [
            "user_id",
            "risk_score",
            "risk_level",
            "anomaly_score",
            "explanation"
        ]
    ]
    .head(10)
    .to_string(index=False)
)

print("\nRisk score validation: PASSED")

print("\nRisk analysis saved to:", OUTPUT_PATH)

print("\nSentinelAI risk analysis completed!")
