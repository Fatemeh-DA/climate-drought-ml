"""
Shared utility functions for data preparation, model evaluation,
performance metric computation, and saving training results.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from numpy.typing import NDArray

from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
NON_FEATURE_COLUMNS = (
    "time",
    "province",
    "location",
)
RANDOM_STATE = 42
TEST_SIZE = 0.2
FIGURE_DPI = 300
CV_FOLDS = 5


def prepare_train_test_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split the dataset into training and testing sets and remove
    non-feature columns from the predictors.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing predictors and the target column.

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test.
    """
    X = df.drop(columns=["spi_class"])
    y = df["spi_class"]

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # Remove non-feature columns if present
    X_train = X_train.drop(
        columns=[col for col in NON_FEATURE_COLUMNS if col in X_train.columns],
        errors="ignore",
    )
    X_test = X_test.drop(
        columns=[col for col in NON_FEATURE_COLUMNS if col in X_test.columns],
        errors="ignore",
    )

    return X_train, X_test, y_train, y_test


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: pd.Series | NDArray,
    model_abbr: str,
    model_prefix: str,
    province_name: str,
) -> None:
    """
    Generate and save the confusion matrix as both an image and a text file.

    Parameters
    ----------
    y_true : pd.Series
        Ground-truth class labels.

    y_pred : pd.Series or NDArray
        Predicted class labels.

    model_abbr : str
        Model abbreviation used in the figure title.

    model_prefix : str
        Model prefix used in the output filename.

    province_name : str
        Name of the province.
    """
    cm = confusion_matrix(y_true, y_pred)
    title = f"Confusion Matrix - {model_abbr} ({province_name})"
    filename = RESULTS_DIR / f"confusion_matrix_{model_prefix}_{province_name}.png"
    _, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)

    with open(RESULTS_DIR / f"{title}.txt", "w") as f:
        f.write(str(cm))

    disp.plot(cmap="Blues", ax=ax, values_format="d")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=FIGURE_DPI)
    plt.close()


def compute_metrics(
    y_true: pd.Series,
    y_pred: pd.Series | NDArray,
    province_name: str,
    model_name: str,
    fold: int | str,
    evaluation_type: str,
) -> dict:
    """
    Compute classification metrics for a single evaluation.

    Parameters
    ----------
    y_true : pd.Series
        Ground-truth class labels.

    y_pred : pd.Series or NDArray
        Predicted class labels.

    province_name : str
        Name of the province.

    model_name : str
        Name of the model.

    fold : int or str
        Cross-validation fold number or "test".

    evaluation_type : str
        Evaluation type (e.g., "cv" or "test").

    Returns
    -------
    dict
        Dictionary containing the computed performance metrics.
    """
    return {
        "province": province_name,
        "model": model_name,
        "fold": fold,
        "type": evaluation_type,
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
    }


def save_results(
    cv_metrics: list[dict], test_metrics: dict, model_prefix: str, province_name: str
) -> None:
    """
    Save cross-validation and test metrics to a CSV file.

    Parameters
    ----------
    cv_metrics : list[dict]
        Performance metrics for each cross-validation fold.

    test_metrics : dict
        Performance metrics on the test set.

    model_prefix : str
        Model prefix used in the output filename.

    province_name : str
        Name of the province.
    """
    results = pd.DataFrame(cv_metrics + [test_metrics])
    results.to_csv(
        RESULTS_DIR / f"{model_prefix}_{province_name}_results.csv", index=False
    )


def compute_cv_metrics(
    model: ClassifierMixin,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    province_name: str,
) -> list[dict]:
    """
    Evaluate a classifier using stratified cross-validation.

    Parameters
    ----------
    model : ClassifierMixin
        Scikit-learn classifier to evaluate.

    model_name : str
        Name of the model.

    X_train : pd.DataFrame
        Training features.

    y_train : pd.Series
        Training labels.

    province_name : str
        Name of the province.

    Returns
    -------
    list[dict]
        Performance metrics for each cross-validation fold.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_metrics = []

    for i, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
        model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        y_pred_val = model.predict(X_train.iloc[val_idx])
        cv_metrics.append(
            compute_metrics(
                y_train.iloc[val_idx],
                y_pred_val,
                province_name,
                model_name,
                fold=i,
                evaluation_type="cv",
            )
        )

    return cv_metrics


def save_best_params(
    best_params: dict,
    province_name: str,
    model_prefix: str,
) -> None:
    """
    Save the best Optuna hyperparameters to a CSV file.

    Parameters
    ----------
    best_params : dict
        Best hyperparameters returned by Optuna.

    province_name : str
        Name of the province.

    model_prefix : str
        Model prefix used in the output filename.
    """

    pd.DataFrame([best_params]).to_csv(
        RESULTS_DIR / f"{model_prefix}_{province_name}_best_params.csv", index=False
    )
