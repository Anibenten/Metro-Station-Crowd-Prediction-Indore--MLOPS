"""Unit tests for read-only data-quality audit functions using synthetic data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from metro_crowd.data_audit import (
    audit_duplicate_rows,
    audit_leaking_column,
    audit_sentinel_value,
    audit_spelling_variants,
    audit_stuck_sensor,
    audit_target_typos,
    audit_unit_mixup,
    run_full_audit,
)


def _base_df(n: int = 12) -> pd.DataFrame:
    """Create a small clean synthetic dataset matching MP042 schema."""
    lines = ["Red Line", "Blue Line", "Yellow Line"]
    day_types = ["weekday", "weekend", "holiday"]
    return pd.DataFrame(
        {
            "record_id": [f"R{i:05d}" for i in range(n)],
            "date": [f"2026-01-{(i % 28) + 1:02d}" for i in range(n)],
            "hour": [8 + (i % 10) for i in range(n)],
            "nearby_offices": [10 + i * 2 for i in range(n)],
            "temp_c": [20.0 + i * 0.5 for i in range(n)],
            "rain_mm": [1.0 + i * 0.3 for i in range(n)],
            "feeder_buses": [5 + i for i in range(n)],
            "ticket_price_rs": [15 + i * 2 for i in range(n)],
            "day_type": [day_types[i % 3] for i in range(n)],
            "line": [lines[i % 3] for i in range(n)],
            "entries_per_hour": [1000 + i * 100 for i in range(n)],
        }
    )


def test_leaking_column_detected_and_clean():
    train = _base_df(10)
    train["gate_count_end_of_hour"] = train["entries_per_hour"] + 5
    holdout = train.drop(columns=["entries_per_hour", "gate_count_end_of_hour"])

    res = audit_leaking_column(train, holdout)
    assert res["present"] is True
    assert res["column"] == "gate_count_end_of_hour"

    clean_train = train.drop(columns=["gate_count_end_of_hour"])
    res_clean = audit_leaking_column(clean_train, holdout)
    assert res_clean["present"] is False
    assert res_clean["column"] is None


def test_unit_mixup_detected_and_clean():
    clean = _base_df(12)
    assert audit_unit_mixup(clean)["present"] is False

    mixed = clean.copy()
    mixed.loc[mixed["line"] == "Yellow Line", "rain_mm"] *= 100
    res = audit_unit_mixup(mixed)
    assert res["present"] is True
    assert res["column"] == "rain_mm"
    assert res["group_value"] == "Yellow Line"
    assert res["factor"] == 100


def test_sentinel_value_detected_and_clean():
    clean = _base_df(12)
    assert audit_sentinel_value(clean)["present"] is False

    bad = clean.copy()
    bad.loc[:5, "feeder_buses"] = -1
    res = audit_sentinel_value(bad, min_count=5)
    assert res["present"] is True
    assert res["column"] == "feeder_buses"
    assert res["value"] == -1
    assert res["count"] == 6


def test_duplicate_rows_detected_and_clean():
    clean = _base_df(10)
    assert audit_duplicate_rows(clean)["present"] is False

    dup = pd.concat([clean, clean.iloc[:3]], ignore_index=True)
    res = audit_duplicate_rows(dup)
    assert res["present"] is True
    assert res["count"] == 3


def test_stuck_sensor_detected_and_clean():
    clean = _base_df(25)
    assert audit_stuck_sensor(clean, min_run_length=20, min_days=7)["present"] is False

    stuck = clean.copy()
    stuck["date"] = [f"2026-02-{i + 1:02d}" for i in range(25)]
    stuck.loc[2:22, "ticket_price_rs"] = 15
    res = audit_stuck_sensor(stuck, min_run_length=20, min_days=7)
    assert res["present"] is True
    assert res["column"] == "ticket_price_rs"
    assert res["start_date"] == "2026-02-03"
    assert res["end_date"] == "2026-02-23"


def test_target_typos_detected_and_clean():
    clean = _base_df(12)
    assert audit_target_typos(clean)["present"] is False

    typo = clean.copy()
    typo.loc[10:, "entries_per_hour"] *= 10
    res = audit_target_typos(typo)
    assert res["present"] is True
    assert res["count"] == 2


def test_spelling_variants_detected_and_clean():
    ref = _base_df(9)
    assert audit_spelling_variants(ref, ref)["present"] is False

    messy = ref.copy()
    messy.loc[0, "day_type"] = "WEEKEND "
    res = audit_spelling_variants(messy, ref)
    assert res["present"] is True
    assert res["column"] == "day_type"
    assert res["true_levels"] == 3


def test_run_full_audit_with_temp_params(tmp_path: Path):
    train = _base_df(12)
    later = _base_df(6)
    holdout = _base_df(6).drop(columns=["entries_per_hour"])

    train_p = tmp_path / "train.csv"
    later_p = tmp_path / "later.csv"
    holdout_p = tmp_path / "holdout.csv"
    train.to_csv(train_p, index=False)
    later.to_csv(later_p, index=False)
    holdout.to_csv(holdout_p, index=False)

    params_p = tmp_path / "params.yaml"
    params_p.write_text(
        yaml.safe_dump(
            {
                "project": {"target_column": "entries_per_hour"},
                "data": {
                    "train_path": str(train_p),
                    "later_path": str(later_p),
                    "holdout_path": str(holdout_p),
                },
            }
        ),
        encoding="utf-8",
    )

    report = run_full_audit(params_p)
    assert report["files"]["train"]["rows"] == 12
    assert report["files"]["holdout"]["has_target"] is False
    assert report["data_issues"]["duplicate_rows"]["present"] is False
