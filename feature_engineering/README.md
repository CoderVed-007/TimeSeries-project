# Feature Engineering Module

## 1. Overview

This module transforms denoised industrial machine sensor data into meaningful time-series features for predictive maintenance.

## 2. Input Dataset

`sensor_denoised.parquet`

The dataset contains 876,100 sensor observations and 28 original columns.

## 3. Feature Engineering Techniques

### 3.1 Rolling Statistical Features

- Rolling Mean
- Rolling Standard Deviation
- Rolling Minimum
- Rolling Maximum

Windows: 6, 12 and 24 observations.

Total: 48 features.

### 3.2 Lag Features

- Lag 1
- Lag 3
- Lag 6
- Lag 12

Total: 16 features.

### 3.3 Sensor Trend Features

- One-observation Difference
- Percentage Change
- Six-observation Difference

Total: 12 features.

### 3.4 Error Features

- Total Error Indicator Count
- Error Indicator Count over 6 observations
- Error Indicator Count over 24 observations

Total: 3 features.

### 3.5 Maintenance Features

- Total Maintenance Indicator Count
- Maintenance Indicator Count over 6 observations
- Maintenance Indicator Count over 24 observations

Total: 3 features.

## 4. Machine Metadata

Machine identifiers are available through `machine_id`.

Separate machine model, installation year and machine age metadata were not available in the current input dataset. These attributes were not artificially generated.

## 5. Error and Maintenance Data

Error and maintenance features are generated from indicators available in the denoised sensor dataset.

These features represent active indicator counts and do not necessarily represent distinct events.

Separate event-level error and maintenance logs have not been independently integrated.

## 6. Missing Value Handling

- Preserve unavailable historical observations.
- Apply a documented warm-up policy during model preparation.
- Do not replace missing target labels.
- Fit imputation procedures using training data only.
- Preserve original timestamps and target labels.

## 7. Data Leakage Prevention

- Generate historical features using past observations only.
- Group time-series calculations by machine.
- Verify chronological evaluation boundaries.
- Exclude future-related target columns from model inputs.
- Verify causal behaviour of the denoising filter.
- Fit scalers and encoders using training data only.

## 8. Output

`outputs/feature_engineered.parquet`

The generated Parquet dataset is excluded from regular Git commits because of its size.

## 9. Objective

Generate meaningful historical and statistical features to support machine failure prediction using machine learning and deep learning models.
