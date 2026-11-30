# Feature Engineering Module

## 1. Overview

This module transforms denoised industrial machine sensor data into meaningful time-series features for predictive maintenance.

## 2. Input Dataset

- `sensor_denoised.parquet`

The input dataset contains 876,100 sensor records and 28 columns.

## 3. Feature Engineering Techniques

### 3.1 Rolling Statistical Features
- Rolling Mean
- Rolling Standard Deviation
- Rolling Minimum
- Rolling Maximum

Windows: 6, 12 and 24 observations.

### 3.2 Lag Features
- Lag 1
- Lag 3
- Lag 6
- Lag 12

### 3.3 Sensor Trend Features
- One-observation Difference
- Percentage Change
- Six-observation Difference

### 3.4 Error Features
- Total Error Count
- Error Count over 6 observations
- Error Count over 24 observations

### 3.5 Maintenance Features
- Total Maintenance Indicator Count
- Maintenance Indicator Count over 6 observations
- Maintenance Indicator Count over 24 observations

## 4. Machine Metadata

Machine identifiers are available through `machine_id`.

Separate machine model, installation year and machine age metadata were not available in the current input dataset. Therefore, these attributes were not artificially generated or merged.

## 5. Missing Value Handling

- Preserve unavailable historical lag observations.
- Avoid replacing missing target labels.
- Apply a documented warm-up policy during model preparation.
- Preserve original timestamps and target labels.

## 6. Data Leakage Prevention

- Generate historical features using past observations only.
- Group time-series calculations by machine.
- Preserve chronological train, validation and test splits.
- Exclude future-related target columns from model input features.
- Fit scalers and encoders on training data only.

## 7. Output

`outputs/feature_engineered.parquet`

## 8. Objective

Generate meaningful historical and statistical features to support machine failure prediction using machine learning and deep learning models.
