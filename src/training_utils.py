from pathlib import Path

from numpy.typing import NDArray
from collections.abc import Sequence

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from sklearn.model_selection import train_test_split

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


def prepare_train_test_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=["spi_class"])
    y = df["spi_class"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # Drop non-numeric cols like 'time' if still there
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
    cm: NDArray, labels: Sequence, title: str, filename: Path
) -> None:
    """
    Save a confusion matrix as both a text file and an image.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix.

    labels : sequence
        Class labels displayed on the axes.

    title : str
        Figure title.

    filename : Path
        Output path for the image.

    """
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=sorted(labels))

    with open(RESULTS_DIR / f"{title}.txt", "w") as f:
        f.write(str(cm))

    disp.plot(cmap="Blues", ax=ax, values_format="d")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=FIGURE_DPI)
    plt.close()


def compute_test_metrics(
    y_true: pd.Series,
    y_pred: NDArray,
    province_name: str,
    model_name: str,
) -> dict:
    test_metrics = {
        "province": province_name,
        "model": model_name,
        "fold": "test",
        "type": "test",
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
    }

    return test_metrics


def save_results(cv_metrics, test_metrics, path):
    all_results = pd.DataFrame(cv_metrics + [test_metrics])
    all_results.to_csv(path)
