# Phase 7 — Final Technical Verification & Safe Cleanup Report

**Project:** Metro Station Crowd Prediction (Indore)  
**Problem ID:** MP042  
**Group ID:** G198  

---

### 1. Project Structure Verification
- **README Group ID (`G198`), Problem ID (`MP042`), & Enrolment Numbers:** **PASS** *(Local runtime verified)* — [README.md](file:///c:/Users/annik/Downloads/G198_MP042/README.md) contains `G198`, `MP042`, and all five enrolment numbers (`S24CSEU1828`, `S24CSEU1787`, `S24CSEU1821`, `S24CSEU1794`, `S24CSEU1743`) from [GROUP.md](file:///c:/Users/annik/Downloads/G198_MP042/GROUP.md).
- **Handbook Directory Layout & Required Files:** **PASS** *(Local runtime verified)* — All 21 required files/paths (`README.md`, `requirements.txt`, `params.yaml`, `src/metro_crowd/__init__.py`, `data/raw/train.csv`, `data/raw/train.csv.dvc`, `data/raw/later.csv`, `data/raw/later.csv.dvc`, `data/raw/holdout_features.csv`, `.dvc/config`, `mlflow.db`, `app/main.py`, `models/model.joblib`, `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`, `k8s/deployment.yaml`, `k8s/service.yaml`, `reports/findings.yaml`, `findings.yaml`, `predictions/holdout_predictions.csv`) exist.
- **Course Handouts Unmodified:** **PASS** — `GROUP.md`, `PROBLEM.md`, and `STUDENT_HANDBOOK.md` remain untouched.

---

### 2. Configuration Verification
- **Pinned `requirements.txt`:** **PASS** *(Local runtime verified)* — All 12 packages are pinned with `==`.
- **`params.yaml` Parsing & Active Paths:** **PASS** *(Local runtime verified)* — Parsed via `yaml.safe_load`; `data.train_path`, `data.later_path`, and `data.holdout_path` point to `data/raw/train.csv`, `data/raw/later.csv`, and `data/raw/holdout_features.csv`.
- **Unused / Informational Config Keys Identified:**
  - `project.name`, `project.problem_id`, `project.group_id`, `project.metric`, `data.raw_dir`, `data.processed_dir`, `cleaning.identifier_columns`, and `outputs.reports_dir` in [params.yaml](file:///c:/Users/annik/Downloads/G198_MP042/params.yaml) are informational/organizational keys not read dynamically at runtime (`data_cleaning.py` uses explicit column parameters; `retrain.py` writes directly to `reports/drift_monitoring_report.md`).
  - `outputs.model_path` in `params.yaml` is only checked by `app/main.py` as a fallback if `models/model.joblib` is absent, and model hyperparameters (e.g., `alpha=10.0`) are defined in `train.py`/`retrain.py` rather than `params.yaml`.

---

### 3. MLflow Verification
*(Local runtime verified read-only against [mlflow.db](file:///c:/Users/annik/Downloads/G198_MP042/mlflow.db); no new runs or mutations performed.)*

- **Tracking URI (`sqlite:///mlflow.db`) & Readability:** **PASS**
- **Experiment (`MP042_Metro_Crowd_Prediction`) & Runs (>= 3):** **PASS** — **4** genuine runs recorded, every run containing `data_sha256=6fa592599346f1e4dea744bf546da3b5ae05bee083c6b86b1d2f7553a78c22a4` and `mae` metrics:
  - `e5d8da0c911341379e2b414af0bb0017` (`v1_Ridge_L2`): `mae=165.6436`, `val_mae=165.6436`, `train_mae=167.4711`
  - `53215853826f4d39bea1cfd3543e55c4` (`v1_Gradient_Boosting`): `mae=199.762`, `val_mae=199.762`, `train_mae=83.9877`
  - `a5299ddb0c4241f99097810e1b614ff4` (`v1_Random_Forest`): `mae=262.2245`, `val_mae=262.2245`, `train_mae=121.5853`
  - `89325fd5a53b431696ed904c09364ac2` (`v2_retrained_ridge`): `mae=533.09`, `mae_v1_on_check=741.804`, `mae_v2_on_check=533.09`
- **Registered Model & Versions (`MP042_Metro_Crowd_Model`):** **PASS**
  - Version `1` -> Run `e5d8da0c911341379e2b414af0bb0017` (original v1)
  - Version `2` -> Run `89325fd5a53b431696ed904c09364ac2` (retrained v2)
- **`champion` Alias:** **PASS** — `champion` alias resolves to Version **2** (`89325fd5a53b431696ed904c09364ac2`).

---

### 4. Model, Data & Prediction Verification
- **`models/model.joblib` Load & 8-Feature Schema:** **PASS** *(Local runtime verified)* — Loads cleanly with `joblib.load`; `feature_names_in_` is `['hour', 'nearby_offices', 'temp_c', 'rain_mm', 'feeder_buses', 'ticket_price_rs', 'day_type', 'line']`.
- **Original Dataset SHA-256 Hashes:** **PASS** *(Local runtime verified)*
  - `data/raw/train.csv`: `6FA592599346F1E4DEA744BF546DA3B5AE05BEE083C6B86B1D2F7553A78C22A4`
  - `data/raw/later.csv`: `AB56C88520A03D4715E82760BEFAFFB5633D49F4DFDE05260D72A7D50C36D672`
  - `data/raw/holdout_features.csv`: `139A5E3FC749B49928DB1FE78CFC3FC6C33B20AD3AB67D2203FFAE05E4A3B05F`
- **Cleaned Dataset Dimensions:** **PASS** *(Local runtime verified)* — [data/processed/train_cleaned.csv](file:///c:/Users/annik/Downloads/G198_MP042/data/processed/train_cleaned.csv) has shape `(1000, 11)`.
- **`findings.yaml` & `reports/findings.yaml` Sync & Nulls:** **PASS** *(Local runtime verified)* — Files are identical (SHA-256 `EEB4CC89AE136991784306A951EF518B6466F59C3486BD897A7D387793E47725`). Only expected `null`s exist for the 3 absent `data_issues` (`unit_mixup`, `target_typos`, `spelling_variants`); all `tracking` and `monitoring` fields are populated.
- **Holdout Predictions ([predictions/holdout_predictions.csv](file:///c:/Users/annik/Downloads/G198_MP042/predictions/holdout_predictions.csv)):** **PASS** *(Local runtime verified)* — Shape `(250, 2)`, columns `['record_id', 'prediction']`, `0` nulls, `float64` predictions, exact `record_id` order match with `holdout_features.csv`, max diff vs `models/model.joblib` is `0.0`.

---

### 5. Pytest Results
- **Full Suite (`.venv\Scripts\python.exe -m pytest -v`):** **PASS** *(Local runtime verified)* — **33 passed, 2 warnings in 16.97s** (0 failures, 0 skipped) using [pytest.ini](file:///c:/Users/annik/Downloads/G198_MP042/pytest.ini).

---

### 6. Docker Results
- **Static Configuration ([Dockerfile](file:///c:/Users/annik/Downloads/G198_MP042/Dockerfile) & [.dockerignore](file:///c:/Users/annik/Downloads/G198_MP042/.dockerignore)):** **PASS** *(Static inspection)*
  - `FROM python:3.12-slim`, copies `requirements.txt` and installs before copying `src/`, `app/`, `models/`, `params.yaml`, exposes `8000`, runs `CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]`.
  - `.dockerignore` excludes `.venv/`, caches, `data/*.csv`, `data/raw/`, `data/processed/`, `.dvc/`, `mlruns/`, `mlartifacts/`, `mlflow.db`, while retaining `models/model.joblib`.
- **Docker Build & Live Container Runtime Verification:** **PASS** *(Verified on actual Windows host via WSL 2 Docker Engine)*
  - **Docker Version / Engine:** Docker `29.9.3` running via WSL 2.
  - **Image Built:** `mp042-api:1.0` (Image ID: `f2bdca3288ae`).
  - **Container:** `mp042-test` (Container ID: `1ae03ce96332`), Status: `Up`, Port mapping: `8000:8000`.
  - **`GET /health`:** HTTP `200`, response `{"status":"ok"}`.
  - **Swagger UI (`/docs`):** HTTP `200`.
  - **`POST /predict` (valid payload):** HTTP `200`, numeric prediction `3311.51902602409`.
  - **Invalid Categorical Inputs:** HTTP `422` returned as expected.
  - **Model Loading & JSON Logs:** Confirmed model loaded from `models/model.joblib`; stdout JSON logs recorded both `model_loaded` and `prediction_request` events (`duration_ms = 525.17`, `prediction = 3311.52`).

---

### 7. GitHub Actions CI Configuration Results
- **Workflow ([.github/workflows/ci.yml](file:///c:/Users/annik/Downloads/G198_MP042/.github/workflows/ci.yml)):** **PASS** *(Static inspection + `yaml.safe_load`)* — First line is literally `on:`, triggers on `push` and `pull_request`, installs `requirements.txt` on `ubuntu-latest` with Python `3.12`, runs `pytest -v`, and does not rely on raw CSVs.
- **Live GitHub Actions Run:** **NOT VERIFIED** *(Pending Phase 8)* — Local repository has not been pushed to GitHub yet; live remote CI execution remains pending until Phase 8.

---

### 8. Kubernetes Results
- **Manifests ([k8s/deployment.yaml](file:///c:/Users/annik/Downloads/G198_MP042/k8s/deployment.yaml) & [k8s/service.yaml](file:///c:/Users/annik/Downloads/G198_MP042/k8s/service.yaml)):** **PASS** *(Static inspection + `yaml.safe_load`)*
  - Deployment `mp042-api`, image `mp042-api:1.0`, `replicas: 4`, containerPort `8000`.
  - Probes on `/health`: `readinessProbe` (`initialDelaySeconds: 5`), `livenessProbe` (`initialDelaySeconds: 15` > readiness).
  - Service `mp042-svc`, port `80` -> `targetPort: 8000`, `selector: {app: mp042-api}` matches Pod template labels.
- **Live Kubernetes Cluster Deployment:** **NOT VERIFIED** *(Untested)* — No Kubernetes cluster deployment was performed; manifests were validated statically.

---

### 9. API & JSON Logging Results
*(Verified both locally via `fastapi.testclient.TestClient` and live inside the `mp042-test` Docker container.)*
- **`GET /health`:** **PASS** — `200`, `{"status": "ok"}`.
- **`POST /predict` (valid 8 fields):** **PASS** — `200`, numeric prediction (`3365.9625...` in TestClient test; `3311.51902602409` in live container test).
- **Validation (`nearby_offices <= 150`, `ticket_price_rs >= 5`, `extra="forbid"`, invalid categories):** **PASS** — `nearby_offices=151` -> `422`, `ticket_price_rs=4` -> `422`, extra field -> `422`, invalid categorical inputs -> `422` (container).
- **JSON Structured Logging:** **PASS** — Emits one single-line JSON log record to `stdout` per prediction (`keys: ['timestamp', 'level', 'logger', 'message', 'event', 'status', 'duration_ms', 'prediction', 'path']`); confirmed `model_loaded` and `prediction_request` events in container logs with no raw request body or personal data logged.

---

### 10. Safe Cleanup Performed
Removed clearly disposable runtime caches only:
- `app\__pycache__`
- `src\metro_crowd\__pycache__`
- `tests\__pycache__`
- `.pytest_cache`

No IDE/Antigravity temporary workspace artifacts (`.vscode`, `.idea`, `.antigravity`, `.gemini`, `*.tmp`, `*.bak`, `*.swp`) were present in the project directory.

---

### 11. Optional / Retained Files
- `.dvc/tmp/rwlock.lock` — Retained inside `.dvc/tmp/` (internal DVC lock file, already ignored via `.dvc/.gitignore`).
- `mlruns/` — Retained (contains logged MLflow model artifacts referenced by `mlflow.db`, ignored by `.gitignore`).
- `data/processed/train_cleaned.csv` — Retained for reproducibility (ignored by `.gitignore`).
- `reports/data_quality_audit.md`, `reports/data_cleaning_report.md`, `reports/drift_monitoring_report.md` — Retained project documentation.

---

### 12. Issues Found & Corrections Made
1. **Holdout CSV Git Ignore Rule ([.gitignore](file:///c:/Users/annik/Downloads/G198_MP042/.gitignore)):**
   - *Issue:* `git check-ignore` showed `data/raw/holdout_features.csv` was ignored by `data/raw/*.csv`.
   - *Correction:* Added `!data/raw/holdout_features.csv` directly under `data/raw/*.csv`.
   - *Verification:* `git check-ignore -v` confirms `data/raw/train.csv` and `data/raw/later.csv` remain ignored while `data/raw/holdout_features.csv`, `data/raw/train.csv.dvc`, and `data/raw/later.csv.dvc` are unignored (`??` in `git status`).
2. **Pytest `src/` Import Path ([pytest.ini](file:///c:/Users/annik/Downloads/G198_MP042/pytest.ini)):**
   - *Issue:* Running `.venv\Scripts\python.exe -m pytest -v` without manually setting `PYTHONPATH=src` raised `ModuleNotFoundError: No module named 'metro_crowd'` on 3 test modules.
   - *Correction:* Created minimal [pytest.ini](file:///c:/Users/annik/Downloads/G198_MP042/pytest.ini) with `pythonpath = src` and `testpaths = tests`.
   - *Verification:* `.venv\Scripts\python.exe -m pytest -v` passed all **33** tests cleanly without `PYTHONPATH` set.

---

### 13. Git & DVC Status
- **Git Initialized, 0 Commits, 0 Remotes:** **PASS** — `git rev-list --all --count` = `0`, `git remote -v` is empty.
- **DVC Initialized & Up to Date:** **PASS** — `dvc status` outputs `Data and pipelines are up to date.`; `data/raw/train.csv.dvc` and `data/raw/later.csv.dvc` exist; `data/raw/holdout_features.csv.dvc` does not exist (`False`).
- **Protected Outputs & Dataset Hashes Unchanged:** **PASS** — Verified identical SHA-256 hashes for all 3 raw CSVs, `models/model.joblib` (`6D7346BABA6B9E7638C3DF5E391C62EA0A6009F6465ABC2475C2D683A0FABC67`), `mlflow.db` (`D45EA4D8BE6BCA57B4BE7447643B549A1BA74ACEC0F22B389D3BBB458F76AE66`), `predictions/holdout_predictions.csv` (`6917D02CC285CF2050EC2522CCA2CFE6E91F8A224AFED84FB1D015BBAFB7F0A9`), and both `findings.yaml` files (`EEB4CC89AE136991784306A951EF518B6466F59C3486BD897A7D387793E47725`).

---

### 14. Final Readiness Assessment
- **Local Pipeline, Data, DVC, MLflow, Model, Predictions, Tests, API, & Docker Container:** **PASS / READY** (local checks and Windows WSL 2 Docker container build & runtime tests verified).
- **Static Manifests Only (Not Cluster-Tested):**
  1. **Kubernetes Deployment & Service (`k8s/deployment.yaml`, `k8s/service.yaml`):** Static validation **PASS**; live Kubernetes cluster deployment **NOT VERIFIED** (untested).
- **Pending Phase 8 Remote Verification:**
  1. **GitHub repository commits, team member attribution, & green GitHub Actions run:** **NOT VERIFIED** (pending Phase 8 push to the public group repository).
