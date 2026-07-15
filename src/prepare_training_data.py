"""
Utilities for preparing sequential training data for Transformer-based
drought classification models.
"""

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler

LOCATION_COLUMNS = ("longitude", "latitude")


def build_sequences_by_location(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    label_col: str = "spi_class",
    window: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate sequential samples grouped by spatial location.

    Each longitude–latitude location is processed independently. Sliding
    windows of consecutive observations are extracted to create Transformer
    input sequences.

    Parameters
    ----------
    df : pd.DataFrame
        Climate observations.

    feature_cols : tuple[str, ...]
        Columns used as input features.

    label_col : str, optional
        Target label column.

    window : int, optional
        Length of each input sequence.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Feature sequences and corresponding labels.
    """
    X, y = [], []

    for _, group in df.groupby(LOCATION_COLUMNS):
        group = group.sort_values("time").reset_index(drop=True)

        for i in range(window, len(group)):
            seq = group.loc[i - window : i - 1, feature_cols].values
            target = group.loc[i, label_col]
            X.append(seq)
            y.append(target)

    return np.array(X), np.array(y)


def prepare_transformer_inputs(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    label_col: str = "spi_class",
    sequence_window: int = 12,
    test_ratio: float = 0.2,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare Transformer input sequences for model training.

    The pipeline constructs sequential samples, optionally standardizes the
    feature values, and performs a chronological train/test split.

    Parameters
    ----------
    df : pd.DataFrame
        Climate observations.

    feature_cols : tuple[str, ...]
        Columns used as input features.

    label_col : str, optional
        Target label column.

    sequence_window : int, optional
        Length of each input sequence.

    test_ratio : float, optional
        Fraction of sequences reserved for testing.

    normalize : bool, optional
        Whether to standardize the input features.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Training features, test features, training labels, and test labels.

    """
    X_seq, y_seq = build_sequences_by_location(
        df, feature_cols, label_col, window=sequence_window
    )

    if normalize:
        original_shape = X_seq.shape

        # Flatten sequences so StandardScaler operates on feature columns.
        X_seq_flat = X_seq.reshape(-1, len(feature_cols))
        scaler = StandardScaler()
        X_seq_scaled = scaler.fit_transform(X_seq_flat)

        # Restore the original sequence structure.
        X_seq = X_seq_scaled.reshape(original_shape)

    # Time-based split (assumes sequences are ordered)
    split_idx = int(len(X_seq) * (1 - test_ratio))
    X_train = X_seq[:split_idx]
    X_test = X_seq[split_idx:]
    y_train = y_seq[:split_idx]
    y_test = y_seq[split_idx:]

    return X_train, X_test, y_train, y_test
