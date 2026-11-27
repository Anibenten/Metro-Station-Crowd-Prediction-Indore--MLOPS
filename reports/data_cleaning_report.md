# MP042 Data Cleaning Report

**Project:** Metro Station Crowd Prediction (Indore)  
**Problem ID:** MP042  
**Group ID:** G198  
**Original Training File:** `data/raw/train.csv`  
**Original Training File SHA-256:** `6fa592599346f1e4dea744bf546da3b5ae05bee083c6b86b1d2f7553a78c22a4`

---

## 1. Executive Summary

This report documents the reproducible cleaning transformations applied to generate `data/processed/train_cleaned.csv` from the original training dataset. All operations strictly adhere to findings verified during the Phase 2 data-quality audit, and the original dataset was never modified or overwritten.

| Stage | Rows | Columns | Description |
|---|---:|---:|---|
| Raw `train.csv` | 1042 | 12 | Original data supplied by client |
| After Deduplication | 1000 | 12 | Removed exact duplicate rows |
| After Leakage Removal | 1000 | 11 | Dropped `gate_count_end_of_hour` |

---

## 2. Cleaning Actions & Exact Counts

### 2.1 Deduplication
- **Duplicate rows removed:** **42**
- **Count before:** 1042 rows
- **Count after:** 1000 unique records
- **Justification:** Exact identical records across all 12 columns represent redundant data logging. Deduplication prevents synthetic over-weighting of repeated observations during training.

### 2.2 Sentinel Value Conversion (`feeder_buses`)
- **Column:** `feeder_buses`
- **Sentinel value:** `-1`
- **Affected rows in cleaned set:** **59** rows
- **Justification:** Feeder bus counts cannot be negative. Negative one was used as a missing-value placeholder. Replacing `-1` with `NaN` allows scikit-learn imputers (e.g. median imputer fitted on the training split) to impute valid values without data leakage.

### 2.3 Stuck Sensor Interval (`ticket_price_rs`)
- **Column:** `ticket_price_rs`
- **Stuck value:** `15`
- **Window:** `2026-02-28` to `2026-03-21` inclusive
- **Affected rows in cleaned set:** **129** rows
- **Justification:** The sensor recording average fare was frozen at 15 rupees for 133 consecutive records (129 unique records) across 21 days. Outside this window, fare values of 15 are genuine transactions and were preserved. Only readings during the frozen interval were set to `NaN` for imputation.

### 2.4 Leakage Column Exclusion (`gate_count_end_of_hour`)
- **Excluded column:** `gate_count_end_of_hour`
- **Pearson correlation with target:** `0.999033`
- **Justification:** End-of-hour turnstile gate counts are recorded *after* the hour finishes. This field is absent from `holdout_features.csv` and the production API payload. Retaining it would introduce catastrophic target leakage. Dropping it from the cleaned dataset guarantees no downstream model can access it.

### 2.5 Features Retained for Model Training
- **Permitted numerical features:** `hour`, `nearby_offices`, `temp_c`, `rain_mm`, `feeder_buses`, `ticket_price_rs`
- **Permitted categorical features:** `day_type`, `line`
- **Metadata columns retained in cleaned CSV:** `record_id`, `date` (for chronological split and traceability, excluded during model training)
- **Target column:** `entries_per_hour`

---

## 3. Imputation Strategy & Leakage Prevention

- All missing values (`feeder_buses` sentinels and `ticket_price_rs` stuck values) remain as `NaN` in `train_cleaned.csv`.
- Imputation is performed inside scikit-learn `Pipeline` objects (`SimpleImputer(strategy='median')`).
- The imputer is fitted strictly on the training partition of the chronological split and applied to the validation partition, ensuring zero data leakage.

---

## 4. Verification & Limitations

- The original training dataset SHA-256 (`6fa592599346f1e4dea744bf546da3b5ae05bee083c6b86b1d2f7553a78c22a4`) was verified before and after the cleaning run.
- `data/raw/train.csv`, `data/raw/later.csv`, and `data/raw/holdout_features.csv` remain intact at their original paths.
- Limitation: While fare 15 was stuck during February–March 2026, stations may have charged standard fares on those days; median imputation serves as a conservative, leak-free reconstruction.
