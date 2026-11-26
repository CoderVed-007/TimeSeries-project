# Predictive Maintenance System using Machine Learning and Deep Learning

## Project Overview

This project aims to build an intelligent Predictive Maintenance System capable of forecasting machine failures before they occur. The objective is to transform continuous sensor streams from industrial machines into actionable maintenance alerts such as:

**"87% probability of failure within the next 24 hours."**

By leveraging machine learning and deep learning techniques, the system helps reduce unplanned downtime, optimize maintenance schedules, and improve operational efficiency.

The project is based on the **Microsoft Azure Predictive Maintenance Dataset**, which contains telemetry readings, failure records, maintenance logs, machine metadata, and error events collected from industrial machines.

---

## Dataset Information

The project uses the Microsoft Azure Predictive Maintenance dataset consisting of:

- 100 industrial machines
- 876,100 hourly telemetry records
- Voltage, rotation speed, pressure, and vibration sensors
- Maintenance history
- Error logs
- Failure records
- Machine metadata (model and age)

---

## Project Workflow

```text
Azure Predictive Maintenance Dataset
                 │
                 ▼
      Data Pipeline & Integration
                 │
                 ├── Data Ingestion
                 ├── Data Cleaning
                 ├── Data Integration
                 ├── Data Labeling
                 ├── Train/Val/Test Split
                 ▼
      Exploratory Data Analysis (EDA)
                 ▼
          Noise Reduction
                 ▼
       Feature Engineering
                 ▼
 Machine Learning Models
 (Random Forest, XGBoost, etc.)
                 ▼
     Deep Learning Models
        (LSTM / GRU)
                 ▼
     Failure Prediction System
                 ▼
Predictive Maintenance Alerts
```

---

## Work Completed

### 1. Data Pipeline & Integration

A complete data pipeline was developed to prepare the Azure Predictive Maintenance dataset for further analysis and modeling.

Features:
- Data ingestion
- Data cleaning
- Error & maintenance integration
- Label generation
- Train/Validation/Test split
- Data validation

Output:

```text
sensor_clean.parquet
failures.parquet
maintenance.parquet
errors.parquet
machines.parquet
quality_report.json
```

---

### 2. Exploratory Data Analysis (EDA)

The processed dataset was analyzed to understand machine behavior,
failure patterns, sensor characteristics, and overall data quality.

Analyses performed:

- Dataset overview
- Missing value analysis
- Class imbalance analysis
- Correlation analysis
- Failure pattern analysis
- Error and maintenance analysis
- Time-series visualization

---

### 3. Noise Reduction

To improve signal quality before feature engineering and model training,
three denoising techniques were evaluated:

- Moving Average (MA)
- Exponential Moving Average (EMA)
- Savitzky-Golay Filter

After comparative analysis, Savitzky-Golay filtering was selected as the
final denoising technique due to its ability to reduce noise while
preserving important degradation patterns and sensor trends.

Output:
- sensor_denoised.parquet
---

## Project Structure

```text
TimeSeries-project/
│
├── data_pipeline/
│   ├── pipeline/
│   │   ├── ingest.py
│   │   ├── clean.py
│   │   ├── integrate.py
│   │   ├── label.py
│   │   ├── split.py
│   │   ├── validate.py
│   │   └── run.py
│   │
│   ├── scripts/
│   │   └── generate_synthetic_data.py
│   │
│   ├── data/
│   │   ├── raw/
│   │   └── processed/
│   │
│   └── README.md
│
├── eda_noise_reduction/
│   ├── eda.ipynb
│   ├── noise_reduction.ipynb
│   └── sensor_denoised.parquet
│
└── README.md
```

---

## Expected Outcome

The final system will predict machine failures before they occur and support proactive maintenance decisions through machine learning and deep learning based predictive analytics.
