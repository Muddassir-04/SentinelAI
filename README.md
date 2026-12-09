# SentinelAI

**ARTEX-inspired behavioural anomaly detection | Research prototype | 9 December 2026**

## Executive summary
SentinelAI translates public research on agentic cyber threats into a defensive machine learning experiment. It learns a baseline of normal synthetic network activity, flags anomalies, assigns heuristic alert priorities and presents evidence in a five-tab Streamlit dashboard. On 310 held-out synthetic observations it achieved 98.77% precision, 100% recall and 99.38% F1. These results establish feasibility on the simulated dataset, not detection of real ARTEX attacks.

## ARTEX research and motivation
Microsoft Threat Intelligence [1] describes ARTEX as an LLM-driven penetration-testing framework with goal definition, planning, worker agents, shared knowledge and reporting. Its misuse accelerates existing techniques. Behavioural monitoring is important because static indicators can vary; rapid, diverse requests and repeated attempts provide defensive signals. ThreatDefence [2] provides complementary detection rules, hunting queries, indicators and test traffic. Neither source supplied training observations for SentinelAI.

| Research-inspired behaviour | Proposed feature |
|---|---|
| Automated request bursts | request_count |
| Broad application discovery | unique_endpoints |
| Unsuccessful attempts | failed_requests |
| Proportion of unsuccessful requests | error_rate |
| Rapid activity | avg_request_interval |
| HTTP method diversity | unique_methods |
| Repeated attempts | retry_count |
| Sensitive resource access | sensitive_path_hits |

These are hypothesised behavioural proxies, not verified ARTEX-specific signatures. The model cannot attribute activity to ARTEX or distinguish AI agents from other automation.

## Architecture
```mermaid
flowchart TD
 A[Synthetic activity] --> B[EDA and eight numerical features]
 B --> C[Normal-only Isolation Forest training]
 C --> D[Normal validation threshold]
 D --> E[Anomaly inference]
 E --> F[Priority scoring and rule-based indicators]
 F --> G[CSV reports and Streamlit dashboard]
 F --> H[System checks and diagnostic evaluation]
```

## Dataset and methodology
2,300 synthetic activity records: 1,500 normal and 200 each for rapid reconnaissance, endpoint enumeration, repeated failures and sensitive-resource probing. The generator uses seed 42. User identifiers and scenario labels are excluded from model inputs. Scenario labels select normal training records and provide evaluation ground truth.

| Split | Normal | Suspicious | Total |
|---|---:|---:|---:|
| Training | 1,200 | 0 | 1,200 |
| Calibration | 150 | 0 | 150 |
| Held-out test | 150 | 160 | 310 |
| Remaining diagnostic-only records | 0 | 640 | 640 |

Isolation Forest uses 200 trees, random_state=42 and contamination='auto'. The model isolates unusual observations through random feature partitions; shorter isolation paths generally indicate anomalies. The workflow uses unsupervised fitting with known normal examples (novelty detection). The anomaly score is the negative of scikit-learn's decision_function. The threshold is the 99th percentile of normal validation scores (approximately 0.1274); scores strictly above it are flagged.

### Priority and explanations
Let s be the anomaly score, t the threshold, and sigma the standard deviation of validation scores (approximately 0.0363, floored at 0.000001). Define d=(s-t)/sigma. For flagged records, priority = 40+60*tanh(max(d,0)/3); otherwise priority = 40*exp(min(d,0)), capped at 39.99. Scores are clipped and rounded to two decimals. Low: below 40; Medium: 40–69.99; High: 70–100. These are fixed-reference heuristic priorities, not probabilities or validated threat severity. Rule-based explanations compare features with normal training 99th percentiles (1st percentile for request interval); they are not causal model attributions.

## Results
| Metric | Held-out synthetic test | Full dataset (diagnostic) |
|---|---:|---:|
| Accuracy | 99.35% | 99.35% |
| Precision | 98.77% | 98.16% |
| Recall | 100% | 100% |
| F1 | 99.38% | 99.07% |
| ROC-AUC | 1.00 | Not reported |
| TN / FP / FN / TP | 148 / 2 / 0 / 160 | 1485 / 15 / 0 / 800 |
| False positive rate | 1.33% | 1.00% |

All four simulated suspicious scenarios were detected (40/40 each on held-out test; 200/200 each in full-dataset diagnostics). Full report: 1,485 Low, 26 Medium and 789 High priority records. All 11 integrity checks and 10 manual dashboard acceptance checks were reported passed. Full-dataset results include training and calibration records and are not independent performance estimates.

## Repository structure
```text
.streamlit/config.toml       # optional theme
src/generate_data.py         # synthetic observations
src/explore_data.py          # EDA
src/train_model.py           # training and calibration
src/analyze_risk.py          # scoring and explanations
src/test_system.py           # integrity and diagnostics
src/app.py                   # dashboard
data/network_activity.csv
models/threshold.json
models/isolation_forest.pkl  # local trained model; regenerate if excluded
reports/                     # generated predictions, metrics and diagnostics
requirements.txt
README.md
```

## Run locally (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/generate_data.py
python src/explore_data.py
python src/train_model.py
python src/analyze_risk.py
python src/test_system.py
python -m streamlit run src/app.py
```
Open http://localhost:8501. The dashboard supports overview, activity investigation, model evaluation, false-positive analysis and project information. It reads stored reports rather than performing live inference.

## Deployment
Subject to employer approval, use an approved GitHub repository and Streamlit Community Cloud. Set entry point to `src/app.py`, branch `main`, and a supported Python version matching tested dependencies. Include `data/network_activity.csv`, `models/threshold.json`, `reports/risk_analysis.csv`, `reports/model_metrics.json` and `reports/model_predictions.csv`. The dashboard does not load the model pickle. Do not publish secrets, internal code, real telemetry or proprietary information. Confirm app access permissions before sharing.

## Limitations and next steps
Synthetic scenarios are deliberately separated, and some generated counts may be physically inconsistent. Validate count constraints and use realistic overlapping distributions, benign automation and independent real-world telemetry. Evaluate temporal splits, drift, false-positive burden and detection latency. The current dataset lacks event timestamps and real ingestion; sequential record IDs are report-local. Positional joins rely on matching order and identifiers, not persistent event IDs. Priority bands are unvalidated, and anomaly detection is not attack attribution. Future work: time-window aggregation, hybrid rule/ML evaluation against public test fixtures, authenticated inference API, monitoring and analyst feedback. Any RAPTOR AI integration is hypothetical and requires internal architecture review.

## References
1. Microsoft Threat Intelligence, 25 November 2026. [What defenders need to know about ARTEX](https://www.microsoft.com/en-us/security/blog/2026/11/25/what-defenders-need-to-know-artex-agentic-ai-framework-threat-actors-abuse/).
2. ThreatDefence. [Agentic Attack Detections](https://github.com/ThreatDefence/agentic-attack-detections).
3. Scikit-learn. [Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html).
4. Streamlit. [Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app).

This defensive research prototype does not reproduce ARTEX or proprietary RPost technology. Publication and licensing require appropriate approval.
