# MP042 Data Drift & Model Monitoring Report

**Project:** Metro Station Crowd Prediction (Indore)  
**Problem ID:** MP042  
**Group ID:** G198  
**Datasets Analyzed:** `data/processed/train_cleaned.csv` (baseline) vs `data/raw/later.csv` (monitoring period)

---

## 1. Population Stability Index (PSI) Analysis

PSI measures how much a feature's distribution in the live monitoring period (`later.csv`, July–August 2026) has shifted relative to baseline training data (`train_cleaned.csv`, January–June 2026), evaluated over 10 bins.

| Feature | PSI (10 Bins) | Drift Classification |
|---|---:|---|
| `hour` | **0.0597** | Little to no significant drift (PSI < 0.10) |
| `nearby_offices` | **5.5268** | Substantial drift (PSI >= 0.25) |
| `temp_c` | **0.0310** | Little to no significant drift (PSI < 0.10) |
| `rain_mm` | **0.0363** | Little to no significant drift (PSI < 0.10) |
| `feeder_buses` | **0.0496** | Little to no significant drift (PSI < 0.10) |
| `ticket_price_rs` | **0.0236** | Little to no significant drift (PSI < 0.10) |

### Key Finding:
- **Most Drifted Feature:** **`nearby_offices`** with a substantial PSI of **`5.5268`** (threshold $\ge 0.25$).
- In training data, `nearby_offices` ranged between 0 and 80 (mean 39.2). In `later.csv`, new commercial office development expanded the range up to 112 (mean 69.5).
- All other numeric features (`hour`, `temp_c`, `rain_mm`, `feeder_buses`, `ticket_price_rs`) exhibited PSI $< 0.06$, indicating stable environmental and transit distributions.

---

## 2. Model Performance by Metro Line (v1 Champion)

Evaluated the existing v1 champion model on the complete `later.csv` dataset ($N = 300$), broken down by metro line:

| Metro Line | Sample Size | MAE (people) |
|---|---:|---:|
| **Blue Line** | 95 | **258.80** |
| **Red Line** | 122 | **1401.93** |
| **Yellow Line** | 83 | **233.86** |

- **Overall MAE on `later.csv`:** **716.77 people**
- **Worst-Served Group:** **`Red Line`** (MAE = **1401.93 people**).
- **Diagnosis:** The Red Line passes through the newly commercialized transit corridor where `nearby_offices` experienced massive upward drift. Because v1 was trained solely on pre-expansion data ($\le 80$ offices), it severely underestimated crowd volumes on Red Line stations.
