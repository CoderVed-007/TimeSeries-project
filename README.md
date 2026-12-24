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

- Data ingestion from multiple sources
- Schema standardization
- Data cleaning and validation
- Sensor data integration
- Error and maintenance event integration
- Failure label generation
- Remaining Useful Life (RUL) calculation
- Machine-level train/validation/test split
- Data contract validation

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

Comprehensive exploratory analysis was conducted on the processed dataset to understand machine behavior and identify predictive failure patterns.

Analyses performed:

- Dataset overview
- Missing value analysis
- Class imbalance analysis
- Sensor distribution analysis
- Correlation analysis
- Outlier analysis
- Pairplot analysis
- Failure vs Healthy machine comparison
- Error frequency analysis
- Maintenance analysis
- Machine-wise failure analysis
- Time-series trend visualization

Key Findings:

- The dataset is highly imbalanced (~2% positive failures).
- Sensor variables show weak correlations, indicating unique information from each sensor.
- Machines approaching failure generally exhibit:
  - Higher voltage
  - Higher pressure
  - Higher vibration
  - Lower rotational speed
- Error events become significantly more frequent before failures.

---

### 3. Noise Reduction

To improve signal quality before feature engineering and model training, noise reduction techniques were evaluated.

Techniques applied:

- Moving Average (MA)
- Exponential Moving Average (EMA)
- Savitzky-Golay Filter

Results:

- Moving Average reduced noise but removed important signal peaks.
- EMA preserved recent trends better but introduced slight lag.
- Savitzky-Golay filtering provided the best balance between smoothing and preservation of degradation patterns.

Selected Method:

**Savitzky-Golay Filter**

Reason:

- Effective noise reduction
- Preserves signal shape
- Retains important peaks and degradation trends
- Suitable for predictive maintenance sensor data

Output:

```text
sensor_denoised.parquet
```

---
### 4. Feature Engineering Module

This module generates meaningful features from denoised
industrial machine sensor data.

Input:

sensor_denoised.parquet

Output:
```text
feature_engineered.parquet
```
---
### 5. ML & DL Modeling

- Developed predictive maintenance models to forecast machine failures within a 24-hour horizon using engineered sensor and maintenance features.
- Implemented and evaluated **XGBoost** and **24-step PyTorch LSTM** models using a machine-level train/validation/test split to prevent data leakage.
- The **LSTM model achieved the best performance** with a PR-AUC of **0.881**, ROC-AUC of **0.993**, and F1-score of **0.767**, outperforming the XGBoost baseline.
- Applied **threshold calibration** to XGBoost, reducing the False Positive Rate from **3.25% to 0.88%** while maintaining **79.5% precision**.
- Built a real-time streaming inference pipeline that generates **NORMAL** and **MAINTENANCE_ALERT** predictions for incoming telemetry data.

Output:
<img width="1600" height="384" alt="image" src="https://github.com/user-attachments/assets/32720516-8c55-4242-af76-65f5f76d6529" />

---
### 6. Failure Prediction Dashboard
<img width="1280" height="771" alt="image" src="https://github.com/user-attachments/assets/66ad5cb7-2894-42ad-b086-e8a6f3579790" />

---

Features:

- Rolling statistics
- Log features
- Trend features
- Machine metadata
- Error frequency
- Maintenance indicators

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
├── feature_engineering/
│   ├── feature_engineering.ipynb
│   └── feature_engineered.parquet
│
├── modelling/
│   ├── utils.py
│   ├── train.py
│   ├── calibrate.py
│   └── predict.py
│
├── models/
│   ├── alert_config.json
│   ├── lstm_maintainance.pt
│   └── xgb_maintainance.json
│
├── reports/
│   ├── evaluation_report.md
│   ├── model_comparision.json
│   └── threshold_calibration.json
│
└── README.md
```

---

## Current Status

✅ Data Pipeline & Integration Completed

✅ Exploratory Data Analysis Completed

✅ Noise Reduction Completed

✅ Feature Engineering Completed

✅ Machine Learning Modeling 

✅ Deep Learning Modeling 

✅ Failure Prediction Dashboard

---

## Expected Outcome

The final system will predict machine failures before they occur and support proactive maintenance decisions through machine learning and deep learning based predictive analytics.



