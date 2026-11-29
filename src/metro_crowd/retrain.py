"""v2 Retraining pipeline, champion promotion evaluation, and holdout prediction for MP042."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
import yaml

from metro_crowd.data_cleaning import load_params
from metro_crowd.monitoring import (
    calculate_feature_drift,
    evaluate_v1_by_group,
    generate_drift_report,
)
from metro_crowd.train import (
    build_candidate_pipelines,
    compute_file_sha256,
)


def split_later_chronological(
    later_df: pd.DataFrame,
    train_ratio: float = 0.70,
    date_col: str = "date",
    hour_col: str = "hour",
    id_col: str = "record_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort later.csv chronologically by date and split into first 70% and last 30%."""
    sort_cols = [c for c in (date_col, hour_col, id_col) if c in later_df.columns]
    sorted_df = later_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    split_idx = int(len(sorted_df) * train_ratio)
    later_train = sorted_df.iloc[:split_idx].copy().reset_index(drop=True)
    later_check = sorted_df.iloc[split_idx:].copy().reset_index(drop=True)
    return later_train, later_check


def evaluate_promotion(
    mae_v1: float,
    mae_v2: float,
    threshold: float = 0.08,
) -> tuple[bool, str, float]:
    """Evaluate client's promotion rule: promote v2 only if MAE is >= 8% lower than v1."""
    if mae_v1 <= 0:
        return False, "keep", 0.0
    improvement = (mae_v1 - mae_v2) / mae_v1
    promote = improvement >= threshold
    decision = "promote" if promote else "keep"
    return promote, decision, round(float(improvement), 4)


def update_findings_all(
    findings_path: str | Path,
    monitoring_results: dict[str, Any],
    champion_version: int | None = None,
) -> None:
    """Update monitoring (and optionally champion_version) in findings.yaml preserving all other fields."""
    path = Path(findings_path)
    if not path.exists():
        return

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML in {path}")

    data["monitoring"] = {
        "psi": monitoring_results["psi"],
        "most_drifted_feature": monitoring_results["most_drifted_feature"],
        "mae_by_group": monitoring_results["mae_by_group"],
        "worst_served_group": monitoring_results["worst_served_group"],
        "mae_v1_on_check": round(float(monitoring_results["mae_v1_on_check"]), 4),
        "mae_v2_on_check": round(float(monitoring_results["mae_v2_on_check"]), 4),
        "decision": monitoring_results["decision"],
    }

    if champion_version is not None and "tracking" in data:
        data["tracking"]["champion_version"] = int(champion_version)

    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def run_pipeline_v2_and_monitoring(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Execute complete Phase 5 workflow: drift monitoring, v2 retrain, promotion, and holdout prediction."""
    config = load_params(params_path)

    raw_train_path = Path(config["data"]["train_path"])
    raw_train_sha256 = compute_file_sha256(raw_train_path)

    cleaned_train_path = Path(config["data"].get("cleaned_train_path", "data/processed/train_cleaned.csv"))
    later_path = Path(config["data"]["later_path"])
    holdout_path = Path(config["data"]["holdout_path"])

    train_df = pd.read_csv(cleaned_train_path)
    later_df = pd.read_csv(later_path)
    holdout_df = pd.read_csv(holdout_path)

    features = config.get("model", {}).get(
        "features",
        ["hour", "nearby_offices", "temp_c", "rain_mm", "feeder_buses", "ticket_price_rs", "day_type", "line"],
    )
    num_cols = config.get("model", {}).get(
        "numerical_features",
        ["hour", "nearby_offices", "temp_c", "rain_mm", "feeder_buses", "ticket_price_rs"],
    )
    cat_cols = config.get("model", {}).get("categorical_features", ["day_type", "line"])
    target_col = config.get("model", {}).get("target", "entries_per_hour")
    random_state = int(config.get("model", {}).get("random_state", 42))

    # --- Step 1: Population Stability Index (PSI) ---
    drift_res = calculate_feature_drift(train_df, later_df, numeric_features=num_cols, num_bins=10)

    # --- Step 2: v1 Evaluation by Metro Line on later.csv ---
    model_path = Path(config.get("outputs", {}).get("model_path", "models/model.joblib"))
    v1_model = joblib.load(model_path)
    group_res = evaluate_v1_by_group(v1_model, later_df, features=features, target_col=target_col)

    # Save drift monitoring markdown report
    generate_drift_report(drift_res, group_res, output_path="reports/drift_monitoring_report.md")

    # --- Step 3: Chronological Split of later.csv (70% train / 30% check) ---
    later_train, later_check = split_later_chronological(later_df, train_ratio=0.70)

    # Evaluate v1 on the last 30% check slice
    v1_check_preds = v1_model.predict(later_check[features])
    mae_v1_on_check = float(mean_absolute_error(later_check[target_col], v1_check_preds))

    # --- Step 4: Retrain v2 on train_cleaned + first 70% of later.csv ---
    # Prepare combined training dataset
    cols_to_use = [c for c in train_df.columns if c in features + [target_col, "record_id", "date"]]
    combined_train = pd.concat(
        [
            train_df[cols_to_use],
            later_train[cols_to_use],
        ],
        ignore_index=True,
    )

    # Build v2 pipeline matching winning Ridge configuration
    candidate_pipelines = build_candidate_pipelines(num_cols, cat_cols, random_state=random_state)
    v2_pipeline: Pipeline = candidate_pipelines["Ridge_L2"]["pipeline"]
    v2_pipeline.fit(combined_train[features], combined_train[target_col])

    # Evaluate v2 on the same last 30% check slice
    v2_check_preds = v2_pipeline.predict(later_check[features])
    mae_v2_on_check = float(mean_absolute_error(later_check[target_col], v2_check_preds))

    # --- Step 5: Promotion Rule Evaluation ---
    promote, decision, improvement = evaluate_promotion(mae_v1_on_check, mae_v2_on_check, threshold=0.08)

    # --- Step 6: MLflow Tracking & Registry ---
    mlflow_cfg = config.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    experiment_name = mlflow_cfg.get("experiment_name", "MP042_Metro_Crowd_Prediction")
    registered_model_name = mlflow_cfg.get("registered_model_name", "MP042_Metro_Crowd_Model")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()

    with mlflow.start_run(run_name="v2_retrained_ridge") as run:
        v2_run_id = run.info.run_id
        mlflow.log_params(
            {
                "model_type": "Ridge",
                "alpha": 10.0,
                "data_sha256": raw_train_sha256,
                "train_source": "train_cleaned + 70% later.csv",
                "combined_train_rows": len(combined_train),
                "check_rows": len(later_check),
                "decision": decision,
            }
        )
        mlflow.log_metrics(
            {
                "mae": mae_v2_on_check,
                "mae_v1_on_check": mae_v1_on_check,
                "mae_v2_on_check": mae_v2_on_check,
                "improvement_pct": improvement * 100,
            }
        )
        mlflow.sklearn.log_model(
            sk_model=v2_pipeline,
            artifact_path="model",
            serialization_format="cloudpickle",
        )

    # Register v2 in MLflow Model Registry
    v2_version_obj = mlflow.register_model(
        model_uri=f"runs:/{v2_run_id}/model",
        name=registered_model_name,
    )
    v2_version_str = str(v2_version_obj.version)

    if promote:
        # Promote v2 to champion
        client.set_registered_model_alias(
            name=registered_model_name,
            alias="champion",
            version=v2_version_str,
        )
        # Update local model.joblib with champion v2
        joblib.dump(v2_pipeline, model_path)
        champion_version_final = int(v2_version_str)
        active_model = v2_pipeline
    else:
        champion_version_final = 1
        active_model = v1_model

    # --- Step 7: Generate Final Holdout Predictions ---
    predictions_dir = Path(config.get("outputs", {}).get("predictions_dir", "predictions"))
    predictions_dir.mkdir(parents=True, exist_ok=True)
    holdout_pred_path = predictions_dir / "holdout_predictions.csv"

    holdout_preds = active_model.predict(holdout_df[features])
    predictions_df = pd.DataFrame(
        {
            "record_id": holdout_df["record_id"],
            "prediction": holdout_preds,
        }
    )
    predictions_df.to_csv(holdout_pred_path, index=False)

    # --- Step 8: Update findings.yaml in both locations ---
    monitoring_dict = {
        "psi": drift_res["psi_by_feature"],
        "most_drifted_feature": drift_res["most_drifted_feature"],
        "mae_by_group": group_res["mae_by_group"],
        "worst_served_group": group_res["worst_served_group"],
        "mae_v1_on_check": mae_v1_on_check,
        "mae_v2_on_check": mae_v2_on_check,
        "decision": decision,
    }
    update_findings_all("findings.yaml", monitoring_dict, champion_version=champion_version_final)
    update_findings_all("reports/findings.yaml", monitoring_dict, champion_version=champion_version_final)

    return {
        "drift": drift_res,
        "groups": group_res,
        "mae_v1_on_check": mae_v1_on_check,
        "mae_v2_on_check": mae_v2_on_check,
        "improvement_pct": improvement * 100,
        "decision": decision,
        "v2_run_id": v2_run_id,
        "champion_version": champion_version_final,
        "holdout_predictions_count": len(predictions_df),
        "holdout_prediction_path": str(holdout_pred_path),
    }


if __name__ == "__main__":
    res = run_pipeline_v2_and_monitoring()
    print("=== Phase 5 Execution Complete ===")
    print("Most drifted feature:", res["drift"]["most_drifted_feature"])
    print("Worst served group:", res["groups"]["worst_served_group"])
    print(f"mae_v1_on_check: {res['mae_v1_on_check']:.4f}")
    print(f"mae_v2_on_check: {res['mae_v2_on_check']:.4f}")
    print(f"Improvement: {res['improvement_pct']:.2f}% -> Decision: {res['decision']}")
    print(f"Champion version: {res['champion_version']}")
    print(f"Holdout predictions saved to: {res['holdout_prediction_path']} ({res['holdout_predictions_count']} rows)")
