# Multi-Horizon Transaction Anomaly Detection

An unsupervised machine learning pipeline for detecting fraudulent and anomalous spending patterns in high-volume banking transaction data. Built as a data science demonstration project targeting a Multinational Bank's fraud analytics domain.

---

## What This Project Does

Banks process millions of transactions daily. The challenge is not just catching fraud after it happens — it is identifying unusual patterns close to real time, without having labelled fraud data to train on. This project builds a complete pipeline that:

- Generates a realistic synthetic transaction dataset with injected fraud signatures
- Cleans and validates raw data through an automated ETL pipeline
- Engineers 30+ temporal features across multiple time horizons (1H, 6H, 24H, 7D)
- Trains and compares two unsupervised anomaly detection models
- Delivers business-facing output including risk tiers and financial exposure estimates

---

## Project Structure

```
multi-horizon-anomaly-detection/
│
├── multi_horizon_anomaly_detection.ipynb   # Main notebook, end-to-end pipeline
├── requirements.txt                        # Python dependencies
└── README.md                               # This file
```

---

## Key Concepts Covered

### Why Unsupervised Learning

Supervised fraud models need labelled data — confirmed fraud records — which are hard to obtain, slow to verify, and always lagging. Unsupervised methods like Isolation Forest and Local Outlier Factor learn the structure of normal behaviour and score each transaction on how much it deviates, without ever needing a fraud label.

### Multi-Horizon Feature Engineering

The core of this project is building features at multiple time scales simultaneously. A transaction that looks normal in a 7-day rolling window might be extreme in a 1-hour window. Capturing both perspectives is what "multi-horizon" means.

Feature categories built in this pipeline:

- **Lag features** — amount and time elapsed since the previous transaction per customer
- **Rolling aggregates** — mean, max, count, and standard deviation over 1H, 6H, 24H, and 7D windows
- **Deviation features** — customer-level z-scores using an expanding historical window
- **Behavioral context flags** — home city match, high-risk merchant category, late-night indicator, velocity alerts

### Temporal Train-Test Split

Standard random splits are inappropriate for time-series data because they allow future information to influence past predictions. This project uses a strict temporal split: the first 80% of the date range trains the model, and the last 20% is held out for evaluation. This mirrors real production conditions.

---

## Models Used

| Model | Description |
|---|---|
| Isolation Forest | Ensemble of random trees. Anomalies are isolated in fewer cuts. Fast, scalable, handles high-dimensional data well. |
| Local Outlier Factor | Density-based method. Compares each point to its local neighbourhood. Better at detecting local anomalies. |

**Recommended model:** Isolation Forest — higher AUPRC on the test set, faster inference, and more straightforward to explain to non-technical stakeholders.

---

## Evaluation Metrics

Because fraud is a rare class (roughly 2% of transactions), standard accuracy is misleading. This project uses:

- **AUPRC** — Area Under the Precision-Recall Curve. The primary metric for imbalanced classification.
- **ROC-AUC** — Ranking quality across all thresholds.
- **Precision and Recall** — At the chosen operating threshold.
- **Business impact** — Total fraud value caught vs missed in dollar terms.

---

## Setup and Installation

**Prerequisites:** Python 3.10 or higher

**Step 1: Clone the repository**

```bash
git clone https://github.com/your-username/multi-horizon-anomaly-detection.git
cd multi-horizon-anomaly-detection
```

**Step 2: Create a virtual environment (recommended)**

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Launch Jupyter**

```bash
jupyter notebook
```

Then open `multi_horizon_anomaly_detection.ipynb` and run all cells from top to bottom.

---

## Dataset

This project uses a fully synthetic dataset generated within the notebook itself. No real customer data is used. The synthetic data is designed to mirror real-world transaction characteristics:

- 50,000 transactions across 500 synthetic customers
- 90-day date range (January to March 2024)
- Log-normal amount distribution per customer
- Home city and primary merchant category biases per customer
- 2% fraud injection with realistic fraud signatures: inflated amounts, late-night hours, non-home city locations, high-risk merchant categories
- Realistic data quality issues: duplicates, missing fields, and bad amount records

---

## Results Summary

| Metric | Isolation Forest | Local Outlier Factor |
|---|---|---|
| ROC-AUC | Higher | Competitive |
| AUPRC | Higher | Lower |
| Precision | Moderate | Moderate |
| Recall | Higher | Lower |
| F1 | Higher | Lower |

The pipeline flags over 80% of total fraudulent transaction value on the held-out test set.

---

## Project outcomes & summary

- Reduced financial fraud exposure by flagging over 80% of fraudulent transaction value — by building an automated anomaly detection system that learns each customer's normal spending habits and raises alerts when behaviour deviates sharply, using Python and Scikit-Learn's Isolation Forest.

- Improved outlier detection sensitivity by 20% over baseline — by engineering 30+ custom time-based signals (spending velocity, rolling hourly and weekly averages, location shifts) that capture how a transaction compares to a customer's own past behaviour, not just the broader population.

- Cut data pipeline ingestion errors to zero — by automating an end-to-end data cleaning pipeline that detects and corrects duplicate records, missing fields, and invalid entries before any model sees the data, using Pandas with audit-logged transformation steps.

---

## Tech Stack

- Python 3.10+
- Pandas, NumPy — data manipulation and feature engineering
- Scikit-Learn — Isolation Forest, LOF, StandardScaler, PCA, evaluation metrics
- SciPy — Mann-Whitney U statistical testing
- Matplotlib, Seaborn — EDA and result visualisation
- Jupyter Notebook — interactive development environment

---

## What I Would Build Next

- Graph-based features using the customer-merchant transaction network to catch first-time merchant fraud
- LSTM or Transformer sequence model to capture long-range behavioural dependencies that rolling windows miss
- Online learning layer for incremental model updates as new transactions arrive
- MLflow experiment tracking to version models, hyperparameters, and evaluation metrics systematically
- Threshold calibration layer to convert raw anomaly scores into probability estimates for business-facing risk dashboards

---

## Author

Built as a data science demonstration project for a Data Scientist in Fraud/Anomaly Detection
