
from pathlib import Path

import pandas as pd


def profile_dataset(file_path: str) -> dict:
    """
    Analyze a CSV dataset and return a structured profile.

    Reports:
    - Dataset dimensions
    - Column names and data types
    - Missing values
    - Duplicate rows
    - Numerical statistics
    - Categorical statistics
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    try:
        df = pd.read_csv(path)
    except Exception as error:
        raise ValueError(
            f"Could not read CSV: {error}"
        ) from error

    if df.empty:
        raise ValueError("Dataset is empty.")

    # Dataset dimensions
    row_count, column_count = df.shape

    # Column data types
    column_types = {
        column: str(dtype)
        for column, dtype in df.dtypes.items()
    }

    # Missing values
    missing_values = {
        column: int(count)
        for column, count in df.isnull().sum().items()
    }

    # Duplicate rows
    duplicate_count = int(df.duplicated().sum())

    # Numerical statistics
    numerical_summary = (
        df.describe(include="number").to_dict()
    )

    # Categorical statistics
    categorical_columns = df.select_dtypes(
        include=["object", "str", "category"]
    )

    categorical_summary = (
        categorical_columns.describe().to_dict()
        if not categorical_columns.empty
        else {}
    )

    return {
        "file_name": path.name,
        "rows": row_count,
        "columns": column_count,
        "column_names": list(df.columns),
        "column_types": column_types,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_count,
        "numerical_summary": numerical_summary,
        "categorical_summary": categorical_summary
    }


def recommend_model(
    file_path: str,
    target_column: str
) -> dict:
    """
    Recommend baseline ML algorithms based on
    the target variable's characteristics.

    Note:
    This uses heuristic-based task detection.
    It is not a substitute for understanding the
    actual meaning of the target variable.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    try:
        df = pd.read_csv(path)
    except Exception as error:
        raise ValueError(
            f"Could not read CSV: {error}"
        ) from error

    if df.empty:
        raise ValueError("Dataset is empty.")

    # Validate target column
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    target = df[target_column].dropna()

    if target.empty:
        raise ValueError(
            "Target column contains no valid values."
        )

    # Count unique target values
    unique_values = target.nunique()

    if unique_values < 2:
        raise ValueError(
            "Target column must contain at least two unique values."
        )

    # Detect problem type and recommend algorithms
    if pd.api.types.is_numeric_dtype(target):

        # Two unique values indicate binary classification
        if unique_values == 2:
            problem_type = "binary_classification"

            algorithms = [
                "Logistic Regression",
                "Decision Tree Classifier",
                "Random Forest Classifier"
            ]

        # Floating-point targets are treated as regression
        elif pd.api.types.is_float_dtype(target):
            problem_type = "regression"

            algorithms = [
                "Linear Regression",
                "Decision Tree Regressor",
                "Random Forest Regressor"
            ]

        # Small number of integer values suggests classification
        elif unique_values <= 10:
            problem_type = "multiclass_classification"

            algorithms = [
                "Logistic Regression",
                "Decision Tree Classifier",
                "Random Forest Classifier"
            ]

        # Larger number of numeric values suggests regression
        else:
            problem_type = "regression"

            algorithms = [
                "Linear Regression",
                "Decision Tree Regressor",
                "Random Forest Regressor"
            ]

    else:
        # Non-numeric targets are treated as classification
        if unique_values <= 10:
            problem_type = "multiclass_classification"
        else:
            problem_type = "high_cardinality_classification"

        algorithms = [
            "Decision Tree Classifier",
            "Random Forest Classifier"
        ]

    return {
        "target_column": target_column,
        "problem_type": problem_type,
        "unique_target_values": int(unique_values),
        "recommended_algorithms": algorithms
    }
