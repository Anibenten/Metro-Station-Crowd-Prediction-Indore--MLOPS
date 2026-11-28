# MP042 Data Quality Audit Report

**Project:** Metro Station Crowd Prediction (Indore)  
**Problem ID:** MP042  
**Group ID:** G198  
**Audit Script:** `python -m metro_crowd.run_audit --params params.yaml`  
**Audit Module:** [src/metro_crowd/data_audit.py](file:///c:/Users/annik/Downloads/G198_MP042/src/metro_crowd/data_audit.py)

---

## 1. Dataset Fingerprints & Profiles (Read-Only)

All checks were executed read-only against the original files configured in `params.yaml`.

| File | Rows | Columns | Target Present | SHA-256 |
|---|---:|---:|---|---|
| `data/raw/train.csv` | 1042 | 12 | Yes (`entries_per_hour`) | `6fa592599346f1e4dea744bf546da3b5ae05bee083c6b86b1d2f7553a78c22a4` |
| `data/raw/later.csv` | 300 | 12 | Yes (`entries_per_hour`) | `ab56c88520a03d4715e82760befaffb5633d49f4dfde05260d72a7d50c36d672` |
| `data/raw/holdout_features.csv` | 250 | 10 | No | `139a5e3fc749b49928db1fe78cfc3fc6c33b20ad3ab67d2203ffae05e4a3b05f` |

Missing (`NaN`) values across all columns in all three datasets: **0**.

---

## 2. Summary of the Seven Data-Quality Checks (`data/raw/train.csv`)

| Issue | Present | Key Findings |
|---|---|---|
| `leaking_column` | **Yes** (`true`) | `gate_count_end_of_hour` (Pearson r = `0.999033`, absent in `holdout_features.csv`) |
| `unit_mixup` | **No** (`false`) | All numeric features share consistent scales across `line` and `day_type` |
| `sentinel_value` | **Yes** (`true`) | `feeder_buses == -1` in `62` raw rows (`59` after deduplication) |
| `duplicate_rows` | **Yes** (`true`) | `42` extra exact duplicate rows (`1042` raw rows -> `1000` unique rows) |
| `stuck_sensor` | **Yes** (`true`) | `ticket_price_rs` stuck at `15` from `2026-02-28` to `2026-03-21` (`133` rows) |
| `target_typos` | **No** (`false`) | `entries_per_hour` ranges smoothly from `602` to `5703` (max sorted gap ratio `1.1699`) |
| `spelling_variants` | **No** (`false`) | `day_type` and `line` in `train.csv` match canonical levels in `later.csv` |

---

## 3. Detailed Evidence

### 3.1 Leaking Column (`present: true`)
- **Column:** `gate_count_end_of_hour`
- **Availability in `holdout_features.csv`:** Absent. Comparing column sets shows `['entries_per_hour', 'gate_count_end_of_hour']` are present in `train.csv` and `later.csv` but missing from `holdout_features.csv`.
- **Relationship with `entries_per_hour`:** In `train.csv`, `gate_count_end_of_hour` has Pearson correlation **`0.999033`** with `entries_per_hour`, with mean absolute difference **`31.263`** people (median `26.0`, max `127.0`).
- **Prediction-time availability:** As defined in `PROBLEM.md` ("count from the gate machines at the end of the hour"), this measurement is only recorded *after* the hour has elapsed. It is unavailable when forecasting station entries ahead of time and is excluded from `POST /predict` and `holdout_features.csv`. Using it as a model feature would cause severe target leakage.

### 3.2 Unit Mix-up (`present: false`)
- Comparing numeric columns (`hour`, `nearby_offices`, `temp_c`, `rain_mm`, `feeder_buses`, `ticket_price_rs`, `gate_count_end_of_hour`, `entries_per_hour`) across `line` (`Blue Line`, `Red Line`, `Yellow Line`) and `day_type` (`weekday`, `weekend`, `holiday`) shows consistent min, median, mean, and max values across every group.
- No group exhibits a 10x, 12x, 60x, 100x, or 1000x scale discrepancy.

### 3.3 Sentinel Value (`present: true`)
- **Column:** `feeder_buses`
- **Value:** `-1`
- **Count:** **`62`** rows in `train.csv` as given (`59` rows after removing exact duplicate rows).
- **Context:** `feeder_buses` represents the count of arriving feeder buses, which cannot be negative. All non-sentinel values in `train.csv` lie in `[0, 40]`, and neither `later.csv` nor `holdout_features.csv` contains `-1` (`min = 0` in both).

### 3.4 Duplicate Rows (`present: true`)
- **Count:** **`42`** extra exact duplicate rows (`df.duplicated().sum() == 42`), and `42` duplicate `record_id` values.
- **Impact:** `train.csv` contains `1042` total rows corresponding to `1000` unique records.
- **Comparison:** `later.csv` and `holdout_features.csv` each contain `0` duplicate rows.

### 3.5 Stuck Sensor (`present: true`)
- **Column:** `ticket_price_rs`
- **Window:** **`2026-02-28`** through **`2026-03-21`** inclusive (`21` distinct dates present in the sorted run).
- **Evidence:** After sorting `train.csv` by `date`, `hour`, and `record_id`, `ticket_price_rs` takes the constant value **`15`** across **`133`** consecutive rows starting on `2026-02-28` and ending on `2026-03-21`.
  - Preceding record (`2026-02-27`, `R00317`): `ticket_price_rs = 26`.
  - Following record (`2026-03-22`, `R00448`): `ticket_price_rs = 29`.
  - Outside this window, `ticket_price_rs` varies across `[10, 60]`.

### 3.6 Target Typos (`present: false`)
- Sorted `entries_per_hour` values span `[602, 5703]` continuously (top 5 values: `5703`, `5531`, `5383`, `5383`, `5332`).
- The largest consecutive sorted ratio is `1.1699`, confirming no 10x extra-zero outlier cluster exists.

### 3.7 Spelling Variants (`present: false`)
- Comparing categorical columns in `train.csv` against clean `later.csv` (and `holdout_features.csv`):
  - `day_type`: exactly 3 clean levels (`holiday`, `weekday`, `weekend`) with 0 unexpected variants.
  - `line`: exactly 3 clean levels (`Blue Line`, `Red Line`, `Yellow Line`) with 0 unexpected variants.

---

## 4. Open / Downstream Considerations (Deferred to Cleaning Phase)

- **Count convention for `sentinel_value`:** `reports/findings.yaml` records `count: 62` (counting rows in `train.csv` as given, per `STUDENT_HANDBOOK.md`); the deduplicated count is `59`.
- **Handling `ticket_price_rs = 15` during `2026-02-28`..`2026-03-21`:** While `15` is a valid fare in isolation, the 133-row constant run indicates stuck readings during that window. Downstream cleaning strategy (imputation vs. flagging/dropping) will be evaluated in Phase 3 without altering `data/raw/train.csv`.
