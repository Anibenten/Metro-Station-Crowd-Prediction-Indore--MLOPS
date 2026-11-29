"""Unit tests for data drift monitoring, group evaluation, and v2 retraining logic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from metro_crowd.monitoring import (
    calculate_feature_drift,
    compute_psi,
    evaluate_v1_by_group,
    interpret_psi,
)
from metro_crowd.retrain import (
    evaluate_promotion,
    split_later_chronological,
)


def test_1_psi_zero_for_identical_distributions():
    """Identical distributions must have PSI very close to 0."""
    data = pd.Series(np.random.normal(loc=50, scale=10, size=500))
    psi = compute_psi(data, data, num_bins=10)
    assert psi < 0.01


def test_2_psi_high_for_shifted_distributions():
    """Significantly shifted distribution must produce high PSI (> 0.25)."""
    ref = pd.Series(np.random.normal(loc=30, scale=5, size=500))
    comp = pd.Series(np.random.normal(loc=70, scale=5, size=500))
    psi = compute_psi(ref, comp, num_bins=10)
    assert psi > 0.50
    assert interpret_psi(psi) == "Substantial drift (PSI >= 0.25)"


def test_3_interpret_psi_thresholds():
    """Verify correct threshold interpretation."""
    assert "Little to no" in interpret_psi(0.04)
    assert "Moderate" in interpret_psi(0.15)
    assert "Substantial" in interpret_psi(0.35)


def test_4_calculate_feature_drift():
    """Verify drift calculation correctly identifies the most drifted column."""
    ref_df = pd.DataFrame(
        {
            "feature_stable": np.random.normal(10, 2, 200),
            "feature_drifted": np.random.normal(20, 2, 200),
        }
    )
    comp_df = pd.DataFrame(
        {
            "feature_stable": np.random.normal(10, 2, 100),
            "feature_drifted": np.random.normal(60, 2, 100),
        }
    )
    res = calculate_feature_drift(
        ref_df, comp_df, numeric_features=["feature_stable", "feature_drifted"]
    )
    assert res["most_drifted_feature"] == "feature_drifted"
    assert res["psi_by_feature"]["feature_drifted"] > res["psi_by_feature"]["feature_stable"]


def test_5_evaluate_v1_by_group():
    """Verify group-level MAE calculation across line categories."""
    df = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "line": [
                "Red Line",
                "Red Line",
                "Blue Line",
                "Blue Line",
                "Yellow Line",
                "Yellow Line",
            ],
            "entries_per_hour": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )
    model = LinearRegression()
    model.fit(df[["x1"]], df["entries_per_hour"])

    res = evaluate_v1_by_group(
        model, df, features=["x1"], target_col="entries_per_hour", group_col="line"
    )
    assert "Red Line" in res["mae_by_group"]
    assert "Blue Line" in res["mae_by_group"]
    assert "Yellow Line" in res["mae_by_group"]
    assert res["counts_by_group"]["Red Line"] == 2


def test_6_split_later_chronological():
    """Verify chronological 70/30 split ordering and proportions."""
    later = pd.DataFrame(
        {
            "record_id": [f"R{i:03d}" for i in range(100)],
            "date": [f"2026-07-{(i % 28) + 1:02d}" for i in range(100)],
            "hour": [i % 24 for i in range(100)],
        }
    )
    train_part, check_part = split_later_chronological(later, train_ratio=0.70)
    assert len(train_part) == 70
    assert len(check_part) == 30
    assert len(pd.concat([train_part, check_part])) == 100


def test_7_promotion_rule_evaluation():
    """Client rule: promote only if MAE on check portion is >= 8% lower than v1."""
    # 20% lower -> promote
    promote, dec, imp = evaluate_promotion(mae_v1=100.0, mae_v2=80.0, threshold=0.08)
    assert promote is True
    assert dec == "promote"
    assert imp == 0.20

    # Exactly 8% lower -> promote
    promote_edge, dec_edge, _ = evaluate_promotion(mae_v1=100.0, mae_v2=92.0, threshold=0.08)
    assert promote_edge is True
    assert dec_edge == "promote"

    # Only 5% lower -> keep
    promote_no, dec_no, imp_no = evaluate_promotion(mae_v1=100.0, mae_v2=95.0, threshold=0.08)
    assert promote_no is False
    assert dec_no == "keep"
    assert imp_no == 0.05
