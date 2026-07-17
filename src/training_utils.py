from pathlib import Path

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

from numpy.typing import NDArray
from collections.abc import Sequence

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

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
    drop_cols = ["time", "province", "location"]
    X_train = X_train.drop(
        columns=[col for col in drop_cols if col in X_train.columns], errors="ignore"
    )
    X_test = X_test.drop(
        columns=[col for col in drop_cols if col in X_test.columns], errors="ignore"
    )

    return X_train, X_test, y_train, y_test


def save_confusion_matrix(cm: NDArray, labels: Sequence, title: str, filename: Path) -> None:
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
