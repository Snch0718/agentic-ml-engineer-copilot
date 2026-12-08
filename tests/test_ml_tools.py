
import pandas as pd
import pytest

from app.agent.ml_tools import profile_dataset, recommend_model



def test_profile_dataset_returns_correct_dimensions():
    profile = profile_dataset("data/customer_churn.csv")

    assert profile["rows"] == 11
    assert profile["columns"] == 6


def test_profile_dataset_detects_missing_values():
    profile = profile_dataset("data/customer_churn.csv")

    assert profile["missing_values"]["age"] == 1
    assert profile["missing_values"]["monthly_charges"] == 1


def test_profile_dataset_detects_duplicate_rows():
    profile = profile_dataset("data/customer_churn.csv")

    assert profile["duplicate_rows"] == 1


def test_profile_dataset_detects_column_types():
    profile = profile_dataset("data/customer_churn.csv")

    assert profile["column_types"]["age"] == "float64"
    assert profile["column_types"]["contract_type"] in ("object", "str")


def test_profile_dataset_returns_numerical_summary():
    profile = profile_dataset("data/customer_churn.csv")

    assert "age" in profile["numerical_summary"]
    assert "monthly_charges" in profile["numerical_summary"]


def test_profile_dataset_rejects_missing_file():
    with pytest.raises(FileNotFoundError):
        profile_dataset("data/does_not_exist.csv")


def test_profile_dataset_rejects_non_csv_file(tmp_path):
    file_path = tmp_path / "dataset.txt"
    file_path.write_text("not a csv")

    with pytest.raises(ValueError):
        profile_dataset(str(file_path))


def test_profile_dataset_rejects_empty_dataset(tmp_path):
    file_path = tmp_path / "empty.csv"
    file_path.write_text("")

    with pytest.raises(ValueError):
        profile_dataset(str(file_path))

def test_recommend_model_detects_binary_classification():
    result = recommend_model(
        "data/customer_churn.csv",
        "churn"
    )

    assert result["problem_type"] == "binary_classification"
    assert result["unique_target_values"] == 2
    assert "Logistic Regression" in result["recommended_algorithms"]


def test_recommend_model_detects_multiclass_classification(tmp_path):
    file_path = tmp_path / "multiclass.csv"
    file_path.write_text(
        "feature,target\n"
        "10,0\n"
        "20,1\n"
        "30,2\n"
        "40,0\n"
        "50,1\n"
        "60,2\n"
    )

    result = recommend_model(str(file_path), "target")

    assert result["problem_type"] == "multiclass_classification"


def test_recommend_model_detects_regression(tmp_path):
    file_path = tmp_path / "regression.csv"
    file_path.write_text(
        "feature,target\n"
        "10,100.5\n"
        "20,150.2\n"
        "30,200.8\n"
        "40,250.1\n"
        "50,300.9\n"
        "60,350.4\n"
    )

    result = recommend_model(str(file_path), "target")

    assert result["problem_type"] == "regression"
    assert "Linear Regression" in result["recommended_algorithms"]


def test_recommend_model_rejects_missing_target(tmp_path):
    file_path = tmp_path / "missing_target.csv"
    file_path.write_text(
        "feature,target\n"
        "10,1\n"
        "20,0\n"
    )

    with pytest.raises(ValueError, match="not found"):
        recommend_model(str(file_path), "unknown")


def test_recommend_model_rejects_single_target_value(tmp_path):
    file_path = tmp_path / "constant_target.csv"
    file_path.write_text(
        "feature,target\n"
        "10,1\n"
        "20,1\n"
        "30,1\n"
    )

    with pytest.raises(ValueError, match="at least two unique values"):
        recommend_model(str(file_path), "target")
