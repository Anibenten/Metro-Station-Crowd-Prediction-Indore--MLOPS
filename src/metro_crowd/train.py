"""Model training, validation, and MLflow experiment tracking pipeline for MP042."""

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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import yaml

from metro_crowd.data_cleaning import load_params, separate_features_and_target


def compute_file_sha256(file_path: str | Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def split_data_chronological(
    df: pd.DataFrame,
    split_ratio: float = 0.8,
    date_col: str = "date",
    hour_col: str = "hour",
    id_col: str = "record_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort chronologically and split into train and validation sets without future leakage."""
    sort_cols = [c for c in (date_col, hour_col, id_col) if c in df.columns]
    sorted_df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    split_idx = int(len(sorted_df) * split_ratio)
    train_split = sorted_df.iloc[:split_idx].copy().reset_index(drop=True)
    val_split = sorted_df.iloc[split_idx:].copy().reset_index(drop=True)
    return train_split, val_split


def create_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build a leak-free scikit-learn ColumnTransformer for numerical and categorical features."""
    if scale_numeric:
        num_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        num_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )

    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, numerical_features),
            ("cat", cat_transformer, categorical_features),
        ],
        remainder="drop",
    )


def build_candidate_pipelines(
    numerical_features: list[str],
    categorical_features: list[str],
    random_state: int = 42,
) -> dict[str, dict[str, Any]]:
    """Define at least three distinct scikit-learn regression configurations for v1."""
    return {
        "Ridge_L2": {
            "name": "Ridge_L2",
            "description": "Ridge linear regression with median imputation and standard scaling",
            "pipeline": Pipeline(
                steps=[
                    (
                        "preprocessor",
                        create_preprocessor(
                            numerical_features, categorical_features, scale_numeric=True
                        ),
                    ),
                    ("regressor", Ridge(alpha=10.0, random_state=random_state)),
                ]
            ),
            "hyperparameters": {
                "model_type": "Ridge",
                "alpha": 10.0,
                "scale_numeric": True,
                "imputer_strategy": "median",
                "random_state": random_state,
            },
        },
        "Gradient_Boosting": {
            "name": "Gradient_Boosting",
            "description": "Gradient boosting tree ensemble with median imputation",
            "pipeline": Pipeline(
                steps=[
                    (
                        "preprocessor",
                        create_preprocessor(
                            numerical_features, categorical_features, scale_numeric=False
                        ),
                    ),
                    (
                        "regressor",
                        GradientBoostingRegressor(
                            n_estimators=150,
                            learning_rate=0.08,
                            max_depth=4,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "hyperparameters": {
                "model_type": "GradientBoostingRegressor",
                "n_estimators": 150,
                "learning_rate": 0.08,
                "max_depth": 4,
                "scale_numeric": False,
                "imputer_strategy": "median",
                "random_state": random_state,
            },
        },
        "Random_Forest": {
            "name": "Random_Forest",
            "description": "Random forest bagging ensemble with median imputation",
            "pipeline": Pipeline(
                steps=[
                    (
                        "preprocessor",
                        create_preprocessor(
                            numerical_features, categorical_features, scale_numeric=False
                        ),
                    ),
                    (
                        "regressor",
                        RandomForestRegressor(
                            n_estimators=150,
                            max_depth=10,
                            min_samples_split=5,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "hyperparameters": {
                "model_type": "RandomForestRegressor",
                "n_estimators": 150,
                "max_depth": 10,
                "min_samples_split": 5,
                "scale_numeric": False,
                "imputer_strategy": "median",
                "random_state": random_state,
            },
        },
    }


def update_findings_yaml(
    findings_path: str | Path,
    experiment_name: str,
    best_run_id: str,
    registered_model_name: str,
    champion_version: str | int,
) -> None:
    """Update the tracking section of findings.yaml while preserving data_issues and monitoring."""
    path = Path(findings_path)
    if not path.exists():
        return

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid yaml in {path}")

    data["tracking"] = {
        "experiment_name": experiment_name,
        "best_run_id": best_run_id,
        "registered_model_name": registered_model_name,
        "champion_version": int(champion_version),
    }

    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def train_and_track_v1(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Train at least 3 models, track in MLflow, register champion v1, and save model.joblib."""
    config = load_params(params_path)

    raw_train_path = Path(config["data"]["train_path"])
    raw_train_sha256 = compute_file_sha256(raw_train_path)

    cleaned_train_path = Path(config["data"].get("cleaned_train_path", "data/processed/train_cleaned.csv"))
    if not cleaned_train_path.exists():
        from metro_crowd.data_cleaning import run_cleaning_pipeline
        run_cleaning_pipeline(params_path)

    cleaned_df = pd.read_csv(cleaned_train_path)

    model_cfg = config.get("model", {})
    feature_cols = model_cfg.get(
        "features",
        ["hour", "nearby_offices", "temp_c", "rain_mm", "feeder_buses", "ticket_price_rs", "day_type", "line"],
    )
    num_cols = model_cfg.get(
        "numerical_features",
        ["hour", "nearby_offices", "temp_c", "rain_mm", "feeder_buses", "ticket_price_rs"],
    )
    cat_cols = model_cfg.get("categorical_features", ["day_type", "line"])
    target_col = model_cfg.get("target", "entries_per_hour")
    split_ratio = float(model_cfg.get("train_val_split_ratio", 0.8))
    random_state = int(model_cfg.get("random_state", 42))

    # Chronological train / validation split
    train_split, val_split = split_data_chronological(cleaned_df, split_ratio=split_ratio)

    X_train, y_train = separate_features_and_target(train_split, target_column=target_col, feature_columns=feature_cols)
    X_val, y_val = separate_features_and_target(val_split, target_column=target_col, feature_columns=feature_cols)

    # MLflow Setup
    mlflow_cfg = config.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    experiment_name = mlflow_cfg.get("experiment_name", "MP042_Metro_Crowd_Prediction")
    registered_model_name = mlflow_cfg.get("registered_model_name", "MP042_Metro_Crowd_Model")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()

    candidates = build_candidate_pipelines(num_cols, cat_cols, random_state=random_state)
    run_results: list[dict[str, Any]] = []

    for name, candidate in candidates.items():
        pipeline: Pipeline = candidate["pipeline"]
        hparams = candidate["hyperparameters"]

        with mlflow.start_run(run_name=f"v1_{name}") as run:
            run_id = run.info.run_id

            # Fit strictly on train split
            pipeline.fit(X_train, y_train)

            # Predict on val split
            val_preds = pipeline.predict(X_val)
            val_mae = float(mean_absolute_error(y_val, val_preds))
            val_rmse = float(np.sqrt(mean_squared_error(y_val, val_preds)))
            val_r2 = float(r2_score(y_val, val_preds))

            # Train metrics for overfitting check
            train_preds = pipeline.predict(X_train)
            train_mae = float(mean_absolute_error(y_train, train_preds))

            # Log parameters
            mlflow.log_params(hparams)
            mlflow.log_param("data_sha256", raw_train_sha256)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("val_rows", len(X_val))
            mlflow.log_param("features_count", len(feature_cols))
            mlflow.log_param("features_list", ",".join(feature_cols))
            mlflow.log_param("target_column", target_col)

            # Log metrics (must contain 'mae')
            mlflow.log_metric("mae", val_mae)
            mlflow.log_metric("val_mae", val_mae)
            mlflow.log_metric("train_mae", train_mae)
            mlflow.log_metric("val_rmse", val_rmse)
            mlflow.log_metric("val_r2", val_r2)

            # Log sklearn model artifact
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format="cloudpickle",
            )

            run_results.append(
                {
                    "name": name,
                    "run_id": run_id,
                    "val_mae": val_mae,
                    "train_mae": train_mae,
                    "val_rmse": val_rmse,
                    "val_r2": val_r2,
                    "pipeline": pipeline,
                    "hyperparameters": hparams,
                }
            )

    # Select best model by lowest validation MAE
    best_candidate = min(run_results, key=lambda item: item["val_mae"])
    best_run_id = best_candidate["run_id"]
    best_pipeline = best_candidate["pipeline"]

    # Register the model in MLflow Model Registry
    model_uri = f"runs:/{best_run_id}/model"
    model_version_obj = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
    champion_version = str(model_version_obj.version)

    # Assign 'champion' alias to version 1
    client.set_registered_model_alias(
        name=registered_model_name,
        alias="champion",
        version=champion_version,
    )

    # Save best pipeline locally to models/model.joblib
    models_dir = Path(config.get("outputs", {}).get("models_dir", "models"))
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(config.get("outputs", {}).get("model_path", "models/model.joblib"))
    joblib.dump(best_pipeline, model_path)

    # Update findings.yaml in both locations
    update_findings_yaml("findings.yaml", experiment_name, best_run_id, registered_model_name, champion_version)
    update_findings_yaml("reports/findings.yaml", experiment_name, best_run_id, registered_model_name, champion_version)

    return {
        "experiment_name": experiment_name,
        "registered_model_name": registered_model_name,
        "champion_version": champion_version,
        "best_run_id": best_run_id,
        "best_model_name": best_candidate["name"],
        "best_val_mae": best_candidate["val_mae"],
        "model_path": str(model_path),
        "raw_train_sha256": raw_train_sha256,
        "all_results": [
            {
                "name": r["name"],
                "run_id": r["run_id"],
                "val_mae": r["val_mae"],
                "val_rmse": r["val_rmse"],
                "val_r2": r["val_r2"],
            }
            for r in run_results
        ],
    }


if __name__ == "__main__":
    result = train_and_track_v1()
    print("Training and tracking complete:")
    print("Best Model:", result["best_model_name"], "Validation MAE:", result["best_val_mae"])
    print("Run ID:", result["best_run_id"])
    print("Registered Model:", result["registered_model_name"], "Version:", result["champion_version"])
