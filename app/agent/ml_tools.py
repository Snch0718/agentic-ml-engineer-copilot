
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor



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


def train_baseline_model(
    file_path: str,
    target_column: str,
    model_name: str = "random_forest",
    test_size: float = 0.2,
    random_state:int = 42
) -> dict:
    """
    Train and evaluate a baseline ML model.

    Supports:
    - Classification: Logistic Regression,
      Decision Tree, Random Forest
    - Regression: Linear Regression,
      Decision Tree, Random Forest

    Uses preprocessing pipelines to prevent
    data leakage.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    if not 0 < test_size < 1:
        raise ValueError(
            "test_size must be between 0 and 1."
        )

    try:
        df = pd.read_csv(path)
    except Exception as error:
        raise ValueError(
            f"Could not read CSV: {error}"
        ) from error

    if df.empty:
        raise ValueError("Dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    # Remove rows where the target is missing.
    df = df.dropna(subset=[target_column])

    # Remove duplicate records.
    df = df.drop_duplicates()

    if len(df) < 10:
        raise ValueError(
            "At least 10 valid rows are required for training."
        )

    # Separate features and target.
    # Customer IDs are identifiers, not predictive features.
    X = df.drop(columns=[target_column])
    y = df[target_column]

    X = X.drop(
        columns=["customer_id"],
        errors="ignore"
    )

    if X.empty:
        raise ValueError("No feature columns available.")

    # Detect classification or regression.
    if pd.api.types.is_numeric_dtype(y):
        if y.nunique() == 2:
            problem_type = "classification"
        elif pd.api.types.is_float_dtype(y):
            problem_type = "regression"
        elif y.nunique() <= 10:
            problem_type = "classification"
        else:
            problem_type = "regression"
    else:
        problem_type = "classification"

    # Select the model.
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=5,
            random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state
        ),
        "linear_regression": LinearRegression(),
        "decision_tree_regressor": DecisionTreeRegressor(
            max_depth=5,
            random_state=random_state
        ),
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=random_state
        )
    }

    if model_name not in models:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Available models: {list(models.keys())}"
        )

    model = models[model_name]

    # Verify that the selected model matches the task.
    classification_models = {
        "logistic_regression",
        "decision_tree",
        "random_forest"
    }

    if problem_type == "classification":
        if model_name not in classification_models:
            raise ValueError(
                "A regression model cannot be used "
                "for a classification target."
            )
    else:
        if model_name in classification_models:
            raise ValueError(
                "A classification model cannot be used "
                "for a regression target."
            )

    # Identify numerical and categorical columns.
    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()

    # Numerical preprocessing.
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing.
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing steps.
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # Combine preprocessing and model training.
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Stratify classification splits to preserve class proportions.
    stratify = None

    if problem_type == "classification":
        class_counts = y.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Each target class needs at least two records."
            )

        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )

    # Train the pipeline.
    pipeline.fit(X_train, y_train)

    # Generate predictions.
    predictions = pipeline.predict(X_test)

    # Evaluate the model.
    if problem_type == "classification":

        metrics = {
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "precision_weighted": float(
                precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )
            ),
            "recall_weighted": float(
                recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )
            ),
            "f1_weighted": float(
                f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )
            ),
            "confusion_matrix": confusion_matrix(
                y_test,
                predictions
            ).tolist(),
            "classification_report": classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )
        }

    else:
        mse = mean_squared_error(y_test, predictions)

        metrics = {
            "r2": float(
                r2_score(y_test, predictions)
            ),
            "mae": float(
                mean_absolute_error(y_test, predictions)
            ),
            "rmse": float(mse ** 0.5)
        }

    return {
        "file_name": path.name,
        "target_column": target_column,
        "problem_type": problem_type,
        "model_name": model_name,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "features_used": X.columns.tolist(),
        "metrics": metrics
    }

def compare_models(
    file_path: str,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42
) -> dict:
    """
    Train multiple baseline models and compare their performance.

    Classification models are ranked by weighted F1 score.
    Regression models are ranked by RMSE (lower is better).
    """

    # Identify the problem type and recommended algorithms.
    recommendation = recommend_model(
        file_path,
        target_column
    )

    problem_type = recommendation["problem_type"]

    # Select compatible models.
    if problem_type in {
        "binary_classification",
        "multiclass_classification"
    }:
        model_names = [
            "logistic_regression",
            "decision_tree",
            "random_forest"
        ]

        ranking_metric = "f1_weighted"
        ranking_direction = "higher_is_better"

    elif problem_type == "regression":
        model_names = [
            "linear_regression",
            "decision_tree_regressor",
            "random_forest_regressor"
        ]

        ranking_metric = "rmse"
        ranking_direction = "lower_is_better"

    else:
        raise ValueError(
            f"Unsupported problem type: {problem_type}"
        )

    results = []

    # Train and evaluate every candidate model.
    for model_name in model_names:

        result = train_baseline_model(
            file_path=file_path,
            target_column=target_column,
            model_name=model_name,
            test_size=test_size,
            random_state=random_state
        )

        results.append({
            "model_name": model_name,
            "metrics": result["metrics"]
        })

    # Rank models according to the selected metric.
    reverse = ranking_direction == "higher_is_better"

    ranked_results = sorted(
        results,
        key=lambda item: item["metrics"][ranking_metric],
        reverse=reverse
    )

    return {
        "file_name": Path(file_path).name,
        "target_column": target_column,
        "problem_type": problem_type,
        "ranking_metric": ranking_metric,
        "ranking_direction": ranking_direction,
        "best_model": ranked_results[0]["model_name"],
        "model_rankings": ranked_results
    }