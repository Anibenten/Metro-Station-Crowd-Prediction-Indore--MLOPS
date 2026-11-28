import hashlib
import yaml
import pandas as pd

from metro_crowd.train import (
    compute_file_sha256,
    split_data_chronological,
    create_preprocessor,
    build_candidate_pipelines,
    update_findings_yaml,
)


def test_compute_file_sha256(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("hello")

    expected = hashlib.sha256(b"hello").hexdigest()

    assert compute_file_sha256(file_path) == expected


def test_split_data_chronological():
    df = pd.DataFrame({
        "date": ["2026-03-03", "2026-03-01", "2026-03-02", "2026-03-04"],
        "hour": [10, 10, 10, 10],
        "record_id": [3, 1, 2, 4],
        "value": [30, 10, 20, 40],
    })

    train, val = split_data_chronological(df, split_ratio=0.75)

    assert len(train) == 3
    assert len(val) == 1
    assert train["value"].tolist() == [10, 20, 30]
    assert val["value"].tolist() == [40]


def test_create_preprocessor():
    df = pd.DataFrame({
        "temperature": [25.0, None, 30.0],
        "station": ["A", "B", "A"],
    })

    preprocessor = create_preprocessor(
        numerical_features=["temperature"],
        categorical_features=["station"],
        scale_numeric=True,
    )

    result = preprocessor.fit_transform(df)

    assert result.shape[0] == 3
    assert result.shape[1] == 3


def test_build_candidate_pipelines():
    candidates = build_candidate_pipelines(
        numerical_features=["temperature"],
        categorical_features=["station"],
    )

    assert len(candidates) == 3
    assert set(candidates.keys()) == {
        "Ridge_L2",
        "Gradient_Boosting",
        "Random_Forest",
    }

    for candidate in candidates.values():
        assert "pipeline" in candidate
        assert "hyperparameters" in candidate


def test_update_findings_yaml(tmp_path):
    findings_path = tmp_path / "findings.yaml"

    original_data = {
        "data_issues": {"duplicates": 5},
        "monitoring": {"enabled": True},
    }

    findings_path.write_text(yaml.safe_dump(original_data))

    update_findings_yaml(
        findings_path,
        "Metro_Experiment",
        "run123",
        "Metro_Model",
        "1",
    )

    with findings_path.open() as file:
        result = yaml.safe_load(file)

    assert result["data_issues"] == original_data["data_issues"]
    assert result["monitoring"] == original_data["monitoring"]
    assert result["tracking"]["experiment_name"] == "Metro_Experiment"
    assert result["tracking"]["best_run_id"] == "run123"
    assert result["tracking"]["registered_model_name"] == "Metro_Model"
    assert result["tracking"]["champion_version"] == 1


def test_update_findings_yaml_missing_file(tmp_path):
    findings_path = tmp_path / "missing.yaml"

    update_findings_yaml(
        findings_path,
        "Experiment",
        "run123",
        "Model",
        "1",
    )

    assert not findings_path.exists()
