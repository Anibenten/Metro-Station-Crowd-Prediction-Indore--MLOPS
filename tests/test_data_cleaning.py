import hashlib
import numpy as np
import pandas as pd
import pytest
import yaml

from metro_crowd.data_cleaning import (
    load_params,
    compute_sha256,
    remove_duplicate_rows,
    handle_sentinel_values,
    handle_stuck_sensor,
    exclude_leakage_and_metadata_columns,
    separate_features_and_target,
    clean_train_dataset,
    generate_cleaning_report,
)


def test_load_params(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("data:\n  train_path: train.csv\n")

    result = load_params(path)

    assert result["data"]["train_path"] == "train.csv"


def test_load_params_invalid_yaml(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("- item1\n- item2\n")

    with pytest.raises(ValueError):
        load_params(path)


def test_compute_sha256(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("hello")

    expected = hashlib.sha256(b"hello").hexdigest()

    assert compute_sha256(path) == expected


def test_remove_duplicate_rows():
    df = pd.DataFrame({
        "value": [10, 20, 10],
        "name": ["A", "B", "A"],
    })

    result, removed = remove_duplicate_rows(df)

    assert len(result) == 2
    assert removed == 1


def test_handle_sentinel_values():
    df = pd.DataFrame({"feeder_buses": [2, -1, 4]})

    result, count = handle_sentinel_values(df)

    assert count == 1
    assert pd.isna(result.loc[1, "feeder_buses"])


def test_handle_stuck_sensor():
    df = pd.DataFrame({
        "date": ["2026-03-01", "2026-03-10", "2026-03-25"],
        "ticket_price_rs": [15, 15, 15],
    })

    result, count = handle_stuck_sensor(df)

    assert count == 2
    assert pd.isna(result.loc[0, "ticket_price_rs"])
    assert pd.isna(result.loc[1, "ticket_price_rs"])
    assert result.loc[2, "ticket_price_rs"] == 15


def test_exclude_leakage_columns():
    df = pd.DataFrame({
        "record_id": [1],
        "date": ["2026-03-01"],
        "gate_count_end_of_hour": [100],
        "hour": [10],
    })

    result, dropped = exclude_leakage_and_metadata_columns(df)

    assert "gate_count_end_of_hour" not in result.columns
    assert "date" in result.columns
    assert dropped == ["gate_count_end_of_hour"]


def test_separate_features_and_target():
    df = pd.DataFrame({
        "hour": [10, 11],
        "station": ["A", "B"],
        "entries_per_hour": [100, 120],
    })

    X, y = separate_features_and_target(
        df,
        feature_columns=["hour", "station"],
    )

    assert list(X.columns) == ["hour", "station"]
    assert y.tolist() == [100, 120]


def test_separate_features_missing_target():
    df = pd.DataFrame({"hour": [10]})

    with pytest.raises(KeyError):
        separate_features_and_target(df)


def test_clean_train_dataset(tmp_path):
    path = tmp_path / "train.csv"

    df = pd.DataFrame({
        "record_id": [1, 2, 3, 3],
        "date": [
            "2026-03-01",
            "2026-03-10",
            "2026-03-25",
            "2026-03-25",
        ],
        "hour": [10, 11, 12, 12],
        "feeder_buses": [2, -1, 4, 4],
        "ticket_price_rs": [15, 15, 15, 15],
        "gate_count_end_of_hour": [100, 120, 130, 130],
        "entries_per_hour": [50, 60, 70, 70],
    })

    df.to_csv(path, index=False)

    params = {
        "cleaning": {
            "sentinel": {
                "column": "feeder_buses",
                "value": -1,
            },
            "stuck_sensor": {
                "column": "ticket_price_rs",
                "stuck_value": 15,
                "start_date": "2026-02-28",
                "end_date": "2026-03-21",
            },
            "leakage_columns": ["gate_count_end_of_hour"],
        }
    }

    result, summary = clean_train_dataset(path, params)

    assert len(result) == 3
    assert summary["duplicate_rows_removed"] == 1
    assert summary["sentinel_values_handled"]["rows_affected"] == 1
    assert summary["stuck_sensor_handled"]["rows_affected"] == 2
    assert "gate_count_end_of_hour" not in result.columns
    assert "date" in result.columns
    assert "record_id" in result.columns
    assert result.loc[2, "ticket_price_rs"] == 15


def test_generate_cleaning_report(tmp_path):
    summary = {
        "raw_train_path": "train.csv",
        "raw_train_sha256": "abc123",
        "raw_dimensions": {"rows": 3, "columns": 4},
        "deduped_rows": 2,
        "duplicate_rows_removed": 1,
        "sentinel_values_handled": {
            "column": "feeder_buses",
            "sentinel_value": -1,
            "rows_affected": 1,
        },
        "stuck_sensor_handled": {
            "column": "ticket_price_rs",
            "stuck_value": 15,
            "start_date": "2026-02-28",
            "end_date": "2026-03-21",
            "rows_affected": 1,
        },
        "leakage_columns_excluded": ["gate_count_end_of_hour"],
        "processed_dimensions": {"rows": 2, "columns": 3},
    }

    report_path = tmp_path / "reports" / "report.md"

    generate_cleaning_report(summary, report_path)

    assert report_path.exists()
    assert "MP042 Data Cleaning Report" in report_path.read_text()
