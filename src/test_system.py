
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "network_activity.csv"

REPORT_PATH = ROOT_DIR / "reports" / "risk_analysis.csv"

REPORT_DIR = ROOT_DIR / "reports"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

original_df = pd.read_csv(DATA_PATH)

df = pd.read_csv(REPORT_PATH)

print("=" * 60)
print("SENTINELAI - SYSTEM TESTING")
print("=" * 60)


# --------------------------------------------------
# 3. DATA INTEGRITY TESTS
# --------------------------------------------------

print("\n1. DATA INTEGRITY TESTS")
print("-" * 40)


tests = {
    "Record count matches": len(df) == len(original_df),

    "Record order matches": df[
        ["user_id", "scenario"]
    ].equals(
        original_df[["user_id", "scenario"]]
    ),

    "No missing values": not df.isnull().any().any(),

    "Valid risk scores": df["risk_score"].between(
        0, 100
    ).all(),

    "Valid risk levels": df["risk_level"].isin(
        ["Low", "Medium", "High"]
    ).all(),

    "Valid predictions": df["prediction"].isin(
        ["Normal", "Suspicious"]
    ).all(),

    "Explanations available": (
        df["explanation"].fillna("").str.strip() != ""
    ).all(),

    "Model file exists": (
        ROOT_DIR / "models" / "isolation_forest.pkl"
    ).exists(),

    "Threshold file exists": (
        ROOT_DIR / "models" / "threshold.json"
    ).exists(),

    # New test 10
    "Suspicious risk levels consistent": df.loc[
        df["prediction"] == "Suspicious",
        "risk_level"
    ].isin(["Medium", "High"]).all(),

    # New test 11
    "Normal risk levels consistent": df.loc[
        df["prediction"] == "Normal",
        "risk_level"
    ].eq("Low").all()
}

for test_name, result in tests.items():

    status = "PASS" if result else "FAIL"

    print(f"{test_name}: {status}")

passed = sum(bool(result) for result in tests.values())

print(f"\nTests passed: {passed}/{len(tests)}")

if passed != len(tests):

    raise RuntimeError(
        "System integrity checks failed."
    )


# --------------------------------------------------
# 4. PREPARE ACTUAL AND PREDICTED LABELS
# --------------------------------------------------

df["actual_label"] = (
    df["scenario"] != "normal"
).astype(int)

df["predicted_label"] = (
    df["prediction"] == "Suspicious"
).astype(int)

y_true = df["actual_label"]

y_pred = df["predicted_label"]


# --------------------------------------------------
# 5. FULL-DATASET EVALUATION
# --------------------------------------------------

print("\n2. FULL-DATASET EVALUATION")
print("-" * 40)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = matrix.ravel()

print("Confusion Matrix:")
print(matrix)

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "Suspicious"],
        zero_division=0
    )
)

false_positive_rate = fp / (fp + tn)

print(
    "False Positive Rate:",
    f"{false_positive_rate * 100:.2f}%"
)


# --------------------------------------------------
# 6. SCENARIO-WISE DETECTION
# --------------------------------------------------

print("\n3. SCENARIO-WISE DETECTION")
print("-" * 40)

scenario_results = df.groupby("scenario").agg(

    total_records=("user_id", "count"),

    flagged_records=("predicted_label", "sum")

)

scenario_results["flagged_percentage"] = (

    scenario_results["flagged_records"]

    / scenario_results["total_records"]

) * 100

print(scenario_results.round(2).to_string())

scenario_results.to_csv(
    REPORT_DIR / "scenario_evaluation.csv"
)


# --------------------------------------------------
# 7. FALSE POSITIVE INVESTIGATION
# --------------------------------------------------

false_positives = df[
    (df["actual_label"] == 0)
    & (df["predicted_label"] == 1)
]

print("\n4. FALSE POSITIVE ANALYSIS")
print("-" * 40)

print("Total false positives:", len(false_positives))

print(
    false_positives[
        [
            "user_id",
            "risk_score",
            "anomaly_score",
            "explanation"
        ]
    ].head(10).to_string(index=False)
)

false_positives.to_csv(
    REPORT_DIR / "false_positives.csv",
    index=False
)


# --------------------------------------------------
# 8. FALSE NEGATIVE INVESTIGATION
# --------------------------------------------------

false_negatives = df[
    (df["actual_label"] == 1)
    & (df["predicted_label"] == 0)
]

print("\n5. FALSE NEGATIVE ANALYSIS")
print("-" * 40)

print("Total false negatives:", len(false_negatives))

false_negatives.to_csv(
    REPORT_DIR / "false_negatives.csv",
    index=False
)


# --------------------------------------------------
# 9. FINAL SUMMARY
# --------------------------------------------------

print("\n6. TESTING SUMMARY")
print("-" * 40)

print("Total observations:", len(df))
print("Correct detections:", tn + tp)
print("Incorrect detections:", fp + fn)
print("Integrity tests passed:", passed)

print("\nReports saved in:", REPORT_DIR)

print("\nSentinelAI system testing completed!")
