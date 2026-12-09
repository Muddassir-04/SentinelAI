
import json
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from pathlib import Path
from sklearn.metrics import confusion_matrix


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = ROOT_DIR / "reports"

RISK_PATH = REPORT_DIR / "risk_analysis.csv"
METRICS_PATH = REPORT_DIR / "model_metrics.json"
PREDICTIONS_PATH = REPORT_DIR / "model_predictions.csv"

DATA_PATH = ROOT_DIR / "data" / "network_activity.csv"

CONFIG_PATH = ROOT_DIR / "models" / "threshold.json"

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

FEATURE_NAMES = {
    "request_count": "Request Count",
    "unique_endpoints": "Unique Endpoints",
    "failed_requests": "Failed Requests",
    "error_rate": "Error Rate",
    "avg_request_interval": "Average Request Interval",
    "unique_methods": "Unique HTTP Methods",
    "retry_count": "Retry Count",
    "sensitive_path_hits": "Sensitive Path Hits"
}


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SentinelAI Security Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🛡️ SentinelAI")

st.subheader(
    "Behavioural Threat Intelligence & Anomaly Detection"
)

st.caption(
    "ARTEX-inspired cybersecurity ML prototype | "
    "Isolation Forest | Synthetic network telemetry"
)


# --------------------------------------------------
# 3. LOAD REPORTS AND ACTIVITY DATA
# --------------------------------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


try:

    df = pd.read_csv(RISK_PATH)

    original_df = pd.read_csv(DATA_PATH)

    test_predictions = pd.read_csv(PREDICTIONS_PATH)

    metrics = load_json(METRICS_PATH)

    config = load_json(CONFIG_PATH)

except (FileNotFoundError, ValueError) as error:

    st.error(f"Unable to load project reports: {error}")

    st.info(
        "Run the data generation, model training "
        "and risk analysis scripts first."
    )

    st.stop()


# --------------------------------------------------
# 4. VALIDATE AND COMBINE DATA
# --------------------------------------------------

# Verify that the risk report and original dataset
# contain matching records in the same order.

if len(df) != len(original_df):

    st.error("Dataset and risk report sizes do not match.")

    st.stop()


if not df[["user_id", "scenario"]].equals(
    original_df[["user_id", "scenario"]]
):

    st.error(
        "Record order does not match the original dataset. "
        "Regenerate the risk analysis report."
    )

    st.stop()


# Create a unique activity ID for each observation.

df.insert(
    0,
    "record_id",
    range(1, len(df) + 1)
)


# Add original numerical features to the report.

for feature in FEATURES:

    df[feature] = original_df[feature].to_numpy()


# Create evaluation labels from synthetic ground truth.

df["actual_label"] = (
    df["scenario"] != "normal"
).astype(int)

df["predicted_label"] = (
    df["prediction"] == "Suspicious"
).astype(int)


# --------------------------------------------------
# 5. CALCULATE DASHBOARD STATISTICS
# --------------------------------------------------

total_records = len(df)

suspicious_count = int(
    (df["prediction"] == "Suspicious").sum()
)

normal_count = int(
    (df["prediction"] == "Normal").sum()
)

high_risk_count = int(
    (df["risk_level"] == "High").sum()
)

medium_risk_count = int(
    (df["risk_level"] == "Medium").sum()
)

low_risk_count = int(
    (df["risk_level"] == "Low").sum()
)

alert_rate = (
    suspicious_count / total_records * 100
)

threshold = config["anomaly_threshold"]

upper_limits = config["feature_upper_limits"]

lower_interval_limit = config[
    "avg_request_interval_lower_limit"
]


# Full-dataset diagnostic confusion matrix.

full_matrix = confusion_matrix(
    df["actual_label"],
    df["predicted_label"],
    labels=[0, 1]
)

tn, fp, fn, tp = full_matrix.ravel()

false_positive_rate = (
    fp / (fp + tn) * 100
    if (fp + tn) > 0 else 0
)


# Independent held-out synthetic test confusion matrix.

test_matrix = confusion_matrix(
    test_predictions["actual_label"],
    test_predictions["predicted_label"],
    labels=[0, 1]
)

test_tn, test_fp, test_fn, test_tp = (
    test_matrix.ravel()
)

test_accuracy = (
    (test_tn + test_tp)
    / test_matrix.sum()
    * 100
)


# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("🛡️ SentinelAI")

    st.success("Reports loaded successfully")

    st.divider()

    st.subheader("System Information")

    st.write("**Model:** Isolation Forest")

    st.write("**Learning:** Unsupervised novelty detection")

    st.write("**Dataset:** Synthetic network activity")

    st.write("**Features:**", len(FEATURES))

    st.write(
        "**Training records:**",
        metrics["training_records"]
    )

    st.write(
        "**Validation records:**",
        metrics["validation_records"]
    )

    st.write(
        "**Testing records:**",
        metrics["testing_records"]
    )

    st.write(
        "**Anomaly threshold:**",
        f"{threshold:.4f}"
    )

    st.divider()

    st.info(
        "This dashboard analyses saved activity reports. "
        "It is not connected to live network traffic."
    )

    if st.button(
        "Refresh Dashboard",
        use_container_width=True
    ):

        st.rerun()


# --------------------------------------------------
# 7. CREATE DASHBOARD TABS
# --------------------------------------------------

overview_tab, investigation_tab, evaluation_tab, \
    false_positive_tab, about_tab = st.tabs([

        "📊 Overview",

        "🔍 Activity Investigation",

        "📈 Model Evaluation",

        "⚠️ False Positives",

        "ℹ️ About Project"
    ])


# ==================================================
# TAB 1: EXECUTIVE OVERVIEW
# ==================================================

with overview_tab:

    st.header("Security Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Activity Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Suspicious Activity",
        f"{suspicious_count:,}"
    )

    col3.metric(
        "Normal Activity",
        f"{normal_count:,}"
    )

    col4.metric(
        "High Priority Alerts",
        f"{high_risk_count:,}"
    )

    st.divider()

    col5, col6, col7 = st.columns(3)

    col5.metric(
        "Alert Rate",
        f"{alert_rate:.2f}%"
    )

    col6.metric(
        "Medium Priority Alerts",
        medium_risk_count
    )

    col7.metric(
        "False Positive Rate",
        f"{false_positive_rate:.2f}%"
    )

    st.caption(
        "Overview statistics describe the complete "
        "synthetic dataset, including training records."
    )

    st.divider()

    left, right = st.columns(2)

    # Risk distribution donut chart.

    with left:

        st.subheader("Risk-Level Distribution")

        fig, ax = plt.subplots(figsize=(6, 4))

        risk_values = [
            low_risk_count,
            medium_risk_count,
            high_risk_count
        ]

        ax.pie(
            risk_values,
            labels=["Low", "Medium", "High"],
            colors=["#22c55e", "#eab308", "#ef4444"],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"width": 0.42}
        )

        ax.text(
            0,
            0,
            f"{total_records:,}\nRecords",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold"
        )

        st.pyplot(fig)

        plt.close(fig)

    # Prediction distribution bar chart.

    with right:

        st.subheader("Model Predictions")

        fig, ax = plt.subplots(figsize=(6, 4))

        bars = ax.bar(
            ["Normal", "Suspicious"],
            [normal_count, suspicious_count],
            color=["#22c55e", "#ef4444"]
        )

        ax.bar_label(bars, padding=4)

        ax.set_ylabel("Activity Records")

        ax.set_ylim(
            0,
            max(normal_count, suspicious_count) * 1.15
        )

        st.pyplot(fig)

        plt.close(fig)

    st.divider()

    st.subheader("Highest Priority Observations")

    top_alerts = df[
        df["prediction"] == "Suspicious"
    ].sort_values(
        "anomaly_score",
        ascending=False
    ).head(10)

    st.dataframe(
        top_alerts[
            [
                "record_id",
                "user_id",
                "risk_score",
                "risk_level",
                "explanation"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# TAB 2: ACTIVITY INVESTIGATION
# ==================================================

with investigation_tab:

    st.header("Activity Investigation")

    st.caption(
        "Filter activity records and inspect "
        "individual behavioural features."
    )

    filter1, filter2, filter3 = st.columns(3)

    with filter1:

        selected_risk = st.multiselect(
            "Risk Level",
            options=["Low", "Medium", "High"],
            default=["Medium", "High"]
        )

    with filter2:

        selected_prediction = st.multiselect(
            "Model Prediction",
            options=["Normal", "Suspicious"],
            default=["Suspicious"]
        )

    with filter3:

        selected_scenarios = st.multiselect(
            "Synthetic Scenario",
            options=sorted(
                df["scenario"].unique().tolist()
            ),
            default=sorted(
                df["scenario"].unique().tolist()
            )
        )

    st.caption(
        "Scenario labels are synthetic ground truth "
        "for demonstration and evaluation only."
    )

    search_user = st.text_input(
        "Search by User ID",
        placeholder="Example: user_077"
    )

    minimum_risk = st.slider(
        "Minimum Risk Score",
        min_value=0,
        max_value=100,
        value=0
    )

    filtered_df = df[

        df["risk_level"].isin(selected_risk)

        & df["prediction"].isin(selected_prediction)

        & df["scenario"].isin(selected_scenarios)

        & (df["risk_score"] >= minimum_risk)

    ].copy()

    if search_user:

        filtered_df = filtered_df[

            filtered_df["user_id"].str.contains(
                search_user,
                case=False,
                na=False,
                regex=False
            )
        ]

    filtered_df = filtered_df.sort_values(
        "anomaly_score",
        ascending=False
    )

    st.write(
        f"Showing {len(filtered_df):,} "
        f"of {total_records:,} activity records."
    )

    display_columns = [
        "record_id",
        "user_id",
        "risk_score",
        "risk_level",
        "prediction",
        "anomaly_score",
        "explanation"
    ]

    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True,
        hide_index=True,
        column_config={

            "risk_score": st.column_config.ProgressColumn(
                "Risk Score",
                min_value=0,
                max_value=100,
                format="%.2f"
            ),

            "anomaly_score": st.column_config.NumberColumn(
                "Anomaly Score",
                format="%.4f"
            )
        }
    )

    st.divider()

    st.subheader("Investigate an Individual Activity")

    if not filtered_df.empty:

        activity_lookup = filtered_df.set_index(
            "record_id"
        )

        selected_id = st.selectbox(

            "Select Activity Record",

            options=activity_lookup.index.tolist(),

            format_func=lambda record_id: (
                f"Record {record_id} | "
                f"{activity_lookup.loc[record_id, 'user_id']} | "
                f"Risk: "
                f"{activity_lookup.loc[record_id, 'risk_score']:.2f}"
            )
        )

        selected_record = activity_lookup.loc[
            selected_id
        ]

        detail1, detail2, detail3, detail4 = (
            st.columns(4)
        )

        detail1.metric(
            "User ID",
            selected_record["user_id"]
        )

        detail2.metric(
            "Risk Score",
            f"{selected_record['risk_score']:.2f}"
        )

        detail3.metric(
            "Risk Level",
            selected_record["risk_level"]
        )

        detail4.metric(
            "Anomaly Score",
            f"{selected_record['anomaly_score']:.4f}"
        )

        st.write(
            "**Model Prediction:**",
            selected_record["prediction"]
        )

        st.write(
            "**Synthetic Ground Truth:**",
            selected_record["scenario"]
        )

        st.subheader("Behavioural Explanation")

        if selected_record["risk_level"] == "High":

            st.error(
                selected_record["explanation"]
            )

        elif selected_record["risk_level"] == "Medium":

            st.warning(
                selected_record["explanation"]
            )

        else:

            st.info(
                selected_record["explanation"]
            )

        st.caption(
            "These are rule-based behavioural indicators, "
            "not direct Isolation Forest feature attributions."
        )

        st.subheader("Numerical Behavioural Features")

        feature_rows = []

        for feature in FEATURES:

            observed_value = float(
                selected_record[feature]
            )

            if feature == "avg_request_interval":

                baseline = lower_interval_limit

                unusual = observed_value < baseline

                comparison = "Lower reference limit"

            else:

                baseline = upper_limits[feature]

                unusual = observed_value > baseline

                comparison = "Upper reference limit"

            feature_rows.append({

                "Feature": FEATURE_NAMES[feature],

                "Observed Value": round(
                    observed_value, 4
                ),

                "Reference Limit": round(
                    baseline, 4
                ),

                "Comparison": comparison,

                "Status": (
                    "Unusual" if unusual
                    else "Within reference"
                )
            })

        feature_table = pd.DataFrame(
            feature_rows
        )

        st.dataframe(
            feature_table,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Reference limits are derived from normal "
            "training activity. Error rate is a fraction "
            "between 0 and 1."
        )

    else:

        st.info(
            "No activity records match the selected filters."
        )

    st.divider()

    st.subheader("Export Investigation Report")

    st.download_button(

        label="Download Filtered Activity Report",

        data=filtered_df.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="sentinelai_activity_report.csv",

        mime="text/csv",

        disabled=filtered_df.empty
    )


# ==================================================
# TAB 3: MODEL EVALUATION
# ==================================================

with evaluation_tab:

    st.header("Machine Learning Model Evaluation")

    st.info(
        "Primary performance metrics are calculated "
        "from the held-out synthetic test dataset."
    )

    m1, m2, m3, m4, m5 = st.columns(5)

    m1.metric(
        "Accuracy",
        f"{test_accuracy:.2f}%"
    )

    m2.metric(
        "Precision",
        f"{metrics['precision'] * 100:.2f}%"
    )

    m3.metric(
        "Recall",
        f"{metrics['recall'] * 100:.2f}%"
    )

    m4.metric(
        "F1 Score",
        f"{metrics['f1_score'] * 100:.2f}%"
    )

    m5.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.2f}"
    )

    st.divider()

    st.subheader("Dataset Split")

    split_table = pd.DataFrame({

        "Dataset": [
            "Training",
            "Validation",
            "Held-out Testing"
        ],

        "Records": [
            metrics["training_records"],
            metrics["validation_records"],
            metrics["testing_records"]
        ]
    })

    st.dataframe(
        split_table,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "The model is trained on normal observations only. "
        "Unused suspicious observations are not included "
        "in the training or validation datasets."
    )

    st.divider()

    st.subheader("Confusion Matrix")

    evaluation_type = st.radio(

        "Evaluation Dataset",

        [
            "Held-out Synthetic Test Set",
            "Full Dataset (Diagnostic Only)"
        ],

        horizontal=True
    )

    if evaluation_type == "Held-out Synthetic Test Set":

        matrix = test_matrix

    else:

        matrix = full_matrix

        st.warning(
            "The full dataset includes training and "
            "validation observations. These results "
            "are not independent performance estimates."
        )

    matrix_left, matrix_right = st.columns(2)

    with matrix_left:

        fig, ax = plt.subplots(figsize=(5, 4))

        image = ax.imshow(
            matrix,
            cmap="Blues"
        )

        ax.set_xticks([0, 1])

        ax.set_yticks([0, 1])

        ax.set_xticklabels(
            ["Normal", "Suspicious"]
        )

        ax.set_yticklabels(
            ["Normal", "Suspicious"]
        )

        ax.set_xlabel("Predicted Label")

        ax.set_ylabel("Actual Label")

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    fontsize=16,
                    fontweight="bold",
                    color=(
                        "white"
                        if matrix[i, j] > matrix.max() / 2
                        else "black"
                    )
                )

        fig.colorbar(image, ax=ax)

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    with matrix_right:

        matrix_tn, matrix_fp, matrix_fn, matrix_tp = (
            matrix.ravel()
        )

        st.metric(
            "True Negatives",
            int(matrix_tn)
        )

        st.metric(
            "True Positives",
            int(matrix_tp)
        )

        st.metric(
            "False Positives",
            int(matrix_fp)
        )

        st.metric(
            "False Negatives",
            int(matrix_fn)
        )

    st.divider()

    st.subheader("Scenario-Wise Detection")

    if evaluation_type == "Held-out Synthetic Test Set":

        evaluation_df = test_predictions

    else:

        evaluation_df = df

    scenario_results = evaluation_df.groupby(
        "scenario"
    ).agg(

        total_records=("user_id", "count"),

        flagged_records=("predicted_label", "sum")
    )

    scenario_results["flagged_percentage"] = (

        scenario_results["flagged_records"]

        / scenario_results["total_records"]

    ) * 100

    st.dataframe(
        scenario_results.round(2),
        use_container_width=True
    )

    st.bar_chart(
        scenario_results["flagged_percentage"]
    )

    st.caption(
        "For normal activity, the flagged percentage "
        "represents the false positive rate."
    )

    st.divider()

    st.subheader("Anomaly Score Distribution")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(

        df.loc[
            df["actual_label"] == 0,
            "anomaly_score"
        ],

        bins=35,

        alpha=0.7,

        label="Normal Ground Truth",

        color="#22c55e"
    )

    ax.hist(

        df.loc[
            df["actual_label"] == 1,
            "anomaly_score"
        ],

        bins=35,

        alpha=0.7,

        label="Suspicious Ground Truth",

        color="#ef4444"
    )

    ax.axvline(

        threshold,

        color="#2563eb",

        linestyle="--",

        linewidth=2,

        label=f"Threshold: {threshold:.4f}"
    )

    ax.set_xlabel("Anomaly Score")

    ax.set_ylabel("Number of Observations")

    ax.legend()

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Distribution shown for the full synthetic dataset. "
        "Scores above the calibrated threshold are flagged."
    )


# ==================================================
# TAB 4: FALSE POSITIVE ANALYSIS
# ==================================================

with false_positive_tab:

    st.header("False Positive and Error Analysis")

    st.caption(
        "Diagnostic analysis of the complete "
        "synthetic dataset."
    )

    false_positives = df[

        (df["actual_label"] == 0)

        & (df["predicted_label"] == 1)

    ].sort_values(
        "anomaly_score",
        ascending=False
    )

    false_negatives = df[

        (df["actual_label"] == 1)

        & (df["predicted_label"] == 0)
    ]

    error1, error2, error3 = st.columns(3)

    error1.metric(
        "False Positives",
        len(false_positives)
    )

    error2.metric(
        "False Negatives",
        len(false_negatives)
    )

    error3.metric(
        "False Positive Rate",
        f"{false_positive_rate:.2f}%"
    )

    st.divider()

    st.subheader("Incorrectly Flagged Normal Activity")

    if not false_positives.empty:

        st.dataframe(

            false_positives[
                [
                    "record_id",
                    "user_id",
                    "risk_score",
                    "risk_level",
                    "anomaly_score",
                    "explanation"
                ]
            ],

            use_container_width=True,

            hide_index=True
        )

        st.download_button(

            label="Download False Positive Report",

            data=false_positives.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="sentinelai_false_positives.csv",

            mime="text/csv"
        )

    else:

        st.success(
            "No false positives in this dataset."
        )

    st.divider()

    st.subheader("Missed Suspicious Activity")

    if not false_negatives.empty:

        st.dataframe(

            false_negatives[
                [
                    "record_id",
                    "user_id",
                    "scenario",
                    "anomaly_score",
                    "explanation"
                ]
            ],

            use_container_width=True,

            hide_index=True
        )

    else:

        st.success(
            "No false negatives in this synthetic dataset."
        )

    st.divider()

    st.subheader("Why False Positives Matter")

    st.markdown("""
    A false positive occurs when normal activity is
    incorrectly classified as suspicious.

    Possible causes include:

    - Legitimate activity with unusual request patterns.
    - Temporary application or network failures.
    - Unusual combinations of behavioural features.
    - An anomaly threshold that is too sensitive.

    In production cybersecurity systems, excessive false
    positives can create alert fatigue and increase the
    workload of security analysts.
    """)


# ==================================================
# TAB 5: ABOUT PROJECT
# ==================================================

with about_tab:

    st.header("About SentinelAI")

    st.markdown("""
    ### Project Objective

    SentinelAI is an ARTEX-inspired behavioural anomaly
    detection prototype that demonstrates how machine
    learning can identify unusual network activity and
    support cybersecurity investigations.

    ### Machine Learning Approach

    The system uses Isolation Forest, an unsupervised
    anomaly detection algorithm trained exclusively on
    normal synthetic activity.

    Anomaly scores are compared against a threshold
    calibrated using separate normal validation data.

    ### System Architecture
    """)

    st.code(
        """
Synthetic Network Activity
            |
            v
Data Processing and Feature Extraction
            |
            v
Isolation Forest Model
            |
            v
Anomaly Score and Threshold Comparison
            |
            v
Risk Scoring and Behavioural Indicators
            |
            v
Security Dashboard and Human Investigation
        """,
        language="text"
    )

    st.markdown("""
    ### Technology Stack

    - Python
    - NumPy
    - Pandas
    - Scikit-learn
    - Matplotlib
    - Joblib
    - Streamlit

    ### Simulated Suspicious Behaviours

    - Rapid reconnaissance
    - Endpoint enumeration
    - Repeated request failures
    - Sensitive-resource probing

    ### Project Limitations

    - The dataset is synthetic and contains no real
      ARTEX attack telemetry.
    - Performance on real enterprise traffic is unverified.
    - Risk scores are heuristic alert priorities, not
      attack probabilities or validated threat severity.
    - Behavioural explanations are rule-based indicators.
    - Anomalous behaviour does not establish malicious intent.
    - The dashboard processes stored reports, not live events.
    - Full-dataset evaluation includes training observations.

    ### Future Enhancements

    - Real-world security telemetry integration.
    - Real-time network activity monitoring.
    - REST API-based model inference.
    - Threat intelligence enrichment.
    - Advanced model explainability.
    - Model drift detection.
    - Human-in-the-loop investigation workflows.
    """)

    st.subheader("Research References")

    st.markdown("""
    - [Microsoft Security Blog - ARTEX Research](
      https://www.microsoft.com/en-us/security/blog/2026/11/25/what-defenders-need-to-know-artex-agentic-ai-framework-threat-actors-abuse/)

    - [ThreatDefence - Agentic Attack Detections](
      https://github.com/ThreatDefence/agentic-attack-detections)

    - [Scikit-learn - Isolation Forest Documentation](
      https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)
    """)

    st.warning(
        "SentinelAI is an independent educational prototype. "
        "It does not reproduce ARTEX or proprietary RPost "
        "technologies."
    )


# --------------------------------------------------
# 8. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "SentinelAI | AI/ML Cybersecurity Research Prototype | "
    "Synthetic Data Only | Human Investigation Required"
)
