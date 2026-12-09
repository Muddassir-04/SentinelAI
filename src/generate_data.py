
import numpy as np
import pandas as pd
from pathlib import Path

# 1. Create a reproducible random number generator
rng = np.random.default_rng(42)

# 2. Store all generated observations here
records = []


# 3. Function to add one activity observation
def add_observation(
    scenario,
    request_count,
    unique_endpoints,
    failed_requests,
    avg_request_interval,
    unique_methods,
    retry_count,
    sensitive_path_hits
):
    records.append({
        "user_id": f"user_{rng.integers(1, 101):03d}",
        "request_count": request_count,
        "unique_endpoints": unique_endpoints,
        "failed_requests": failed_requests,
        "error_rate": failed_requests / request_count,
        "avg_request_interval": avg_request_interval,
        "unique_methods": unique_methods,
        "retry_count": retry_count,
        "sensitive_path_hits": sensitive_path_hits,
        "scenario": scenario
    })


# 4. Generate normal user activity (1500 observations)
for _ in range(1500):
    requests = int(rng.integers(5, 60))

    add_observation(
        "normal",
        requests,
        int(rng.integers(1, min(12, requests) + 1)),
        int(rng.binomial(requests, 0.03)),
        float(rng.uniform(2, 30)),
        int(rng.integers(1, 4)),
        int(rng.poisson(1)),
        int(rng.integers(0, 3))
    )


# 5. Generate rapid reconnaissance activity (200 observations)
for _ in range(200):
    requests = int(rng.integers(150, 701))

    add_observation(
        "rapid_reconnaissance",
        requests,
        int(rng.integers(40, 181)),
        int(rng.binomial(requests, 0.12)),
        float(rng.uniform(0.02, 0.30)),
        int(rng.integers(2, 5)),
        int(rng.integers(10, 81)),
        int(rng.integers(0, 9))
    )


# 6. Generate endpoint enumeration activity (200 observations)
for _ in range(200):
    requests = int(rng.integers(80, 301))

    add_observation(
        "endpoint_enumeration",
        requests,
        int(rng.integers(30, min(150, requests) + 1)),
        int(rng.binomial(requests, 0.08)),
        float(rng.uniform(0.3, 3)),
        int(rng.integers(1, 5)),
        int(rng.integers(5, 41)),
        int(rng.integers(0, 6))
    )


# 7. Generate repeated failed-request activity (200 observations)
for _ in range(200):
    requests = int(rng.integers(30, 151))

    add_observation(
        "repeated_failures",
        requests,
        int(rng.integers(2, 21)),
        int(rng.binomial(requests, rng.uniform(0.55, 0.95))),
        float(rng.uniform(0.2, 5)),
        int(rng.integers(1, 4)),
        int(rng.integers(20, 101)),
        int(rng.integers(0, 4))
    )


# 8. Generate sensitive-resource probing activity (200 observations)
for _ in range(200):
    requests = int(rng.integers(20, 101))

    add_observation(
        "sensitive_resource_probing",
        requests,
        int(rng.integers(5, 36)),
        int(rng.binomial(requests, rng.uniform(0.15, 0.60))),
        float(rng.uniform(0.3, 5)),
        int(rng.integers(1, 5)),
        int(rng.integers(5, 31)),
        int(rng.integers(8, 41))
    )


# 9. Convert observations into a Pandas DataFrame
df = pd.DataFrame(records)

# 10. Shuffle the observations
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# 11. Save the dataset as a CSV file
project_root = Path(__file__).resolve().parents[1]
output_path = project_root / "data" / "network_activity.csv"

df.to_csv(output_path, index=False)


# 12. Display dataset information
print("\nSentinelAI dataset generated successfully!")

print("\nDataset shape:", df.shape)

print("\nScenario distribution:")
print(df["scenario"].value_counts())

print("\nFirst five observations:")
print(df.head())

print("\nDataset saved at:")
print(output_path)
