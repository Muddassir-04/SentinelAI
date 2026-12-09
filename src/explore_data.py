
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate the project and dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "network_activity.csv"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# 2. Load the dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("SENTINELAI - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 3. Understand the dataset
print("\n1. DATASET OVERVIEW")
print("-" * 40)

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nData types:")
print(df.dtypes)

# 4. Check missing values
print("\n2. MISSING VALUE ANALYSIS")
print("-" * 40)

print(df.isnull().sum())

# 5. Check duplicate records
print("\n3. DUPLICATE ANALYSIS")
print("-" * 40)

print("Duplicate rows:", df.duplicated().sum())

# 6. Statistical summary
print("\n4. STATISTICAL SUMMARY")
print("-" * 40)

print(df.describe().round(2))

# 7. Scenario distribution
print("\n5. SCENARIO DISTRIBUTION")
print("-" * 40)

print(df["scenario"].value_counts())

print("\nScenario percentages:")
print(
    (df["scenario"].value_counts(normalize=True) * 100)
    .round(2)
)

# 8. Compare numerical features across scenarios
print("\n6. BEHAVIOURAL COMPARISON")
print("-" * 40)

features = [
    "request_count",
    "unique_endpoints",
    "failed_requests",
    "error_rate",
    "avg_request_interval",
    "unique_methods",
    "retry_count",
    "sensitive_path_hits"
]

print(
    df.groupby("scenario")[features]
    .mean()
    .round(2)
)

# 9. Visualisation: Scenario distribution
plt.figure(figsize=(11, 6))

df["scenario"].value_counts().plot(
    kind="bar",
    edgecolor="black"
)

plt.title("Distribution of Cybersecurity Activity Scenarios")
plt.xlabel("Scenario")
plt.ylabel("Number of Observations")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "scenario_distribution.png",
    dpi=150
)
plt.close()

# 10. Visualisation: Request count by scenario
plt.figure(figsize=(12, 6))

df.boxplot(
    column="request_count",
    by="scenario",
    grid=False
)

plt.title("Request Count Across Different Scenarios")
plt.suptitle("")
plt.xlabel("Scenario")
plt.ylabel("Request Count")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "request_count_comparison.png",
    dpi=150
)
plt.close()

# 11. Visualisation: Correlation heatmap
correlation = df[features].corr()

plt.figure(figsize=(10, 8))

plt.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(features)),
    features,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(features)),
    features
)

plt.title("Feature Correlation Heatmap")

# Display correlation values
for i in range(len(features)):
    for j in range(len(features)):
        plt.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "correlation_heatmap.png",
    dpi=150
)
plt.close()

# 12. Final summary
print("\n7. EDA COMPLETED")
print("-" * 40)

print("Total observations:", len(df))
print("Total features:", len(features))
print("Missing values:", df.isnull().sum().sum())
print("Duplicate records:", df.duplicated().sum())

print("\nCharts saved in:", REPORT_DIR)

print("\nSentinelAI EDA completed successfully!")
