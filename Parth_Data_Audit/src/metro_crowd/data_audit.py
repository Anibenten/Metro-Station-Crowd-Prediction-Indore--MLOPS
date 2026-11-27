"""Read-only data profiling and data-quality audit functions for MP042."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml


KNOWN_UNIT_FACTORS = (10, 12, 60, 100, 1000)


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load YAML project configuration using yaml.safe_load."""
    with Path(params_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected mapping in {params_path}, got {type(config).__name__}")
    return config


def compute_sha256(file_path: str | Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest for a file."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def profile_dataframe(df: pd.DataFrame, target_col: str = "entries_per_hour") -> dict[str, Any]:
    """Summarize basic shape, columns, dtypes, and missing counts of a DataFrame."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(count) for col, count in df.isna().sum().items()},
        "has_target": target_col in df.columns,
    }


def audit_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str = "entries_per_hour",
    corr_threshold: float = 0.95,
) -> dict[str, Any]:
    """Detect non-target columns missing from holdout and strongly correlated with target."""
    missing_from_holdout = sorted(
        col for col in train_df.columns if col != target_col and col not in holdout_df.columns
    )
    candidates: list[dict[str, Any]] = []

    if target_col in train_df.columns:
        target_series = pd.to_numeric(train_df[target_col], errors="coerce")
        for col in missing_from_holdout:
            col_series = pd.to_numeric(train_df[col], errors="coerce")
            valid = col_series.notna() & target_series.notna()
            if valid.sum() < 2:
                continue
            corr = float(col_series[valid].corr(target_series[valid]))
            abs_diff = (col_series[valid] - target_series[valid]).abs()
            candidates.append(
                {
                    "column": col,
                    "pearson_corr": round(corr, 6),
                    "mean_abs_diff": round(float(abs_diff.mean()), 4),
                    "max_abs_diff": round(float(abs_diff.max()), 4),
                    "is_leak": abs(corr) >= corr_threshold,
                }
            )

    leaking = [c for c in candidates if c["is_leak"]]
    if leaking:
        top = max(leaking, key=lambda item: abs(item["pearson_corr"]))
        return {
            "present": True,
            "column": top["column"],
            "missing_from_holdout": missing_from_holdout,
            "candidates": candidates,
        }

    return {
        "present": False,
        "column": None,
        "missing_from_holdout": missing_from_holdout,
        "candidates": candidates,
    }


def _nearest_unit_factor(ratio: float) -> int | None:
    """Match an observed group ratio to a standard unit conversion factor if close."""
    for factor in KNOWN_UNIT_FACTORS:
        if 0.8 * factor <= ratio <= 1.25 * factor:
            return factor
    return None


def audit_unit_mixup(
    train_df: pd.DataFrame,
    group_col: str = "line",
    numeric_cols: Iterable[str] | None = None,
    ratio_threshold: float = 5.0,
) -> dict[str, Any]:
    """Detect whether one group records a numeric column in a scaled unit."""
    if group_col not in train_df.columns:
        return {"present": False, "column": None, "group_value": None, "factor": None, "details": []}

    if numeric_cols is None:
        numeric_cols = [
            col
            for col in train_df.select_dtypes(include=["number"]).columns
            if col != group_col
        ]

    findings: list[dict[str, Any]] = []
    for col in numeric_cols:
        grouped = train_df.groupby(group_col)[col].agg(["min", "median", "mean", "max"])
        if len(grouped) < 2:
            continue

        medians = grouped["median"].astype(float)
        overall_median = float(medians.median())
        if overall_median == 0:
            continue

        for grp_val, row in grouped.iterrows():
            other_medians = medians.drop(index=grp_val)
            baseline = float(other_medians.median())
            if baseline <= 0 or float(row["median"]) <= 0:
                continue

            high_ratio = float(row["median"]) / baseline
            low_ratio = baseline / float(row["median"])
            if high_ratio >= ratio_threshold:
                factor = _nearest_unit_factor(high_ratio)
                findings.append(
                    {
                        "column": col,
                        "group_value": str(grp_val),
                        "observed_ratio": round(high_ratio, 4),
                        "direction": "larger",
                        "factor": factor,
                    }
                )
            elif low_ratio >= ratio_threshold:
                factor = _nearest_unit_factor(low_ratio)
                findings.append(
                    {
                        "column": col,
                        "group_value": str(grp_val),
                        "observed_ratio": round(low_ratio, 4),
                        "direction": "smaller",
                        "factor": round(1.0 / factor, 6) if factor else None,
                    }
                )

    if findings:
        best = max(findings, key=lambda item: item["observed_ratio"])
        return {
            "present": True,
            "column": best["column"],
            "group_value": best["group_value"],
            "factor": best["factor"],
            "details": findings,
        }

    return {
        "present": False,
        "column": None,
        "group_value": None,
        "factor": None,
        "details": [],
    }


def audit_sentinel_value(
    train_df: pd.DataFrame,
    numeric_cols: Iterable[str] | None = None,
    candidate_sentinels: tuple[int | float, ...] = (-1, -999, 999, 9999),
    min_count: int = 5,
) -> dict[str, Any]:
    """Detect repeated sentinel placeholder numbers in numeric columns."""
    if numeric_cols is None:
        numeric_cols = list(train_df.select_dtypes(include=["number"]).columns)

    hits: list[dict[str, Any]] = []
    for col in numeric_cols:
        series = train_df[col].dropna()
        if series.empty:
            continue
        counts = series.value_counts()
        for sentinel in candidate_sentinels:
            cnt = int(counts.get(sentinel, 0))
            if cnt >= min_count:
                hits.append(
                    {
                        "column": col,
                        "value": int(sentinel) if float(sentinel).is_integer() else float(sentinel),
                        "count": cnt,
                    }
                )

    if hits:
        top = max(hits, key=lambda item: item["count"])
        return {
            "present": True,
            "column": top["column"],
            "value": top["value"],
            "count": top["count"],
            "all_hits": hits,
        }

    return {"present": False, "column": None, "value": None, "count": None, "all_hits": []}


def audit_duplicate_rows(train_df: pd.DataFrame, id_col: str = "record_id") -> dict[str, Any]:
    """Count exact duplicate rows (and duplicate IDs if present)."""
    extra_copies = int(train_df.duplicated().sum())
    duplicate_ids = int(train_df[id_col].duplicated().sum()) if id_col in train_df.columns else None
    return {
        "present": extra_copies > 0,
        "count": extra_copies if extra_copies > 0 else None,
        "raw_rows": int(len(train_df)),
        "unique_rows": int(len(train_df) - extra_copies),
        "duplicate_ids": duplicate_ids,
    }


def audit_stuck_sensor(
    train_df: pd.DataFrame,
    date_col: str = "date",
    feature_cols: Iterable[str] | None = None,
    min_run_length: int = 20,
    min_days: int = 7,
) -> dict[str, Any]:
    """Sort by date and detect long consecutive constant runs in numeric columns."""
    if date_col not in train_df.columns or train_df.empty:
        return {
            "present": False,
            "column": None,
            "start_date": None,
            "end_date": None,
            "details": [],
        }

    sort_cols = [c for c in (date_col, "hour", "record_id") if c in train_df.columns]
    ordered = train_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    if feature_cols is None:
        feature_cols = [
            col
            for col in ordered.select_dtypes(include=["number"]).columns
            if col not in {"hour"}
        ]

    hits: list[dict[str, Any]] = []
    for col in feature_cols:
        series = ordered[col]
        run_ids = (series != series.shift()).cumsum()
        runs = ordered.groupby(run_ids, sort=False).agg(
            value=(col, "first"),
            row_count=(col, "size"),
            start_date=(date_col, "min"),
            end_date=(date_col, "max"),
            distinct_days=(date_col, "nunique"),
        )
        stuck = runs[(runs["row_count"] >= min_run_length) & (runs["distinct_days"] >= min_days)]
        for _, row in stuck.iterrows():
            val = row["value"]
            val_py = int(val) if isinstance(val, (np.integer, int)) else float(val)
            hits.append(
                {
                    "column": col,
                    "stuck_value": val_py,
                    "row_count": int(row["row_count"]),
                    "distinct_days": int(row["distinct_days"]),
                    "start_date": str(row["start_date"]),
                    "end_date": str(row["end_date"]),
                }
            )

    if hits:
        longest = max(hits, key=lambda item: (item["distinct_days"], item["row_count"]))
        return {
            "present": True,
            "column": longest["column"],
            "start_date": longest["start_date"],
            "end_date": longest["end_date"],
            "stuck_value": longest["stuck_value"],
            "row_count": longest["row_count"],
            "distinct_days": longest["distinct_days"],
            "details": hits,
        }

    return {
        "present": False,
        "column": None,
        "start_date": None,
        "end_date": None,
        "details": [],
    }


def audit_target_typos(
    train_df: pd.DataFrame,
    target_col: str = "entries_per_hour",
    gap_ratio_threshold: float = 3.0,
) -> dict[str, Any]:
    """Check sorted target values for an upper cluster separated by a large gap (~10x typos)."""
    if target_col not in train_df.columns or train_df[target_col].dropna().empty:
        return {"present": False, "count": None, "max_value": None, "max_gap_ratio": None}

    values = np.sort(pd.to_numeric(train_df[target_col], errors="coerce").dropna().to_numpy())
    if len(values) < 5:
        return {
            "present": False,
            "count": None,
            "max_value": float(values[-1]),
            "max_gap_ratio": None,
        }

    positive_prev = values[:-1] > 0
    ratios = np.where(positive_prev, values[1:] / np.maximum(values[:-1], 1e-9), 1.0)
    max_idx = int(np.argmax(ratios))
    max_gap_ratio = float(ratios[max_idx])

    # Only treat a gap as upper-tail 10x typos if the split sits above the bulk (e.g. upper 20%)
    outlier_count = int(len(values) - (max_idx + 1))
    is_upper_tail = outlier_count <= max(1, int(0.2 * len(values)))
    if max_gap_ratio >= gap_ratio_threshold and is_upper_tail:
        return {
            "present": True,
            "count": outlier_count,
            "max_value": float(values[-1]),
            "threshold_below_outliers": float(values[max_idx]),
            "threshold_above_bulk": float(values[max_idx + 1]),
            "max_gap_ratio": round(max_gap_ratio, 4),
        }

    return {
        "present": False,
        "count": None,
        "min_value": float(values[0]),
        "max_value": float(values[-1]),
        "max_gap_ratio": round(max_gap_ratio, 4),
    }


def audit_spelling_variants(
    train_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    categorical_cols: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compare text columns in train_df against clean canonical categories in reference_df."""
    if categorical_cols is None:
        categorical_cols = [
            col
            for col in reference_df.select_dtypes(include=["object", "string", "category"]).columns
            if col not in {"record_id", "date"} and col in train_df.columns
        ]

    issues: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for col in categorical_cols:
        train_levels = sorted(train_df[col].dropna().astype(str).unique().tolist())
        ref_levels = sorted(reference_df[col].dropna().astype(str).unique().tolist())
        extra_levels = sorted(set(train_levels) - set(ref_levels))
        summary[col] = {
            "train_levels": train_levels,
            "reference_levels": ref_levels,
            "extra_in_train": extra_levels,
        }
        if extra_levels:
            issues.append(
                {
                    "column": col,
                    "true_levels": len(ref_levels),
                    "extra_levels": extra_levels,
                }
            )

    if issues:
        worst = max(issues, key=lambda item: len(item["extra_levels"]))
        return {
            "present": True,
            "column": worst["column"],
            "true_levels": worst["true_levels"],
            "columns": summary,
        }

    return {
        "present": False,
        "column": None,
        "true_levels": None,
        "columns": summary,
    }


def run_full_audit(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Run all read-only data profiling and seven-issue checks using params.yaml paths."""
    config = load_params(params_path)
    data_cfg = config["data"]
    target_col = config.get("project", {}).get("target_column", "entries_per_hour")

    train_path = Path(data_cfg["train_path"])
    later_path = Path(data_cfg["later_path"])
    holdout_path = Path(data_cfg["holdout_path"])

    train_df = pd.read_csv(train_path)
    later_df = pd.read_csv(later_path)
    holdout_df = pd.read_csv(holdout_path)

    return {
        "files": {
            "train": {"path": str(train_path), "sha256": compute_sha256(train_path), **profile_dataframe(train_df, target_col)},
            "later": {"path": str(later_path), "sha256": compute_sha256(later_path), **profile_dataframe(later_df, target_col)},
            "holdout": {"path": str(holdout_path), "sha256": compute_sha256(holdout_path), **profile_dataframe(holdout_df, target_col)},
        },
        "data_issues": {
            "leaking_column": audit_leaking_column(train_df, holdout_df, target_col=target_col),
            "unit_mixup": audit_unit_mixup(train_df, group_col="line"),
            "sentinel_value": audit_sentinel_value(train_df),
            "duplicate_rows": audit_duplicate_rows(train_df),
            "stuck_sensor": audit_stuck_sensor(train_df, date_col="date"),
            "target_typos": audit_target_typos(train_df, target_col=target_col),
            "spelling_variants": audit_spelling_variants(train_df, later_df),
        },
    }
