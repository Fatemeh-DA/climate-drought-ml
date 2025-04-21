import pandas as pd
import numpy as np
from typing import Tuple





def build_sequences(
    df: pd.DataFrame,
    feature_cols: list,
    label_col: str = 'spi_class',
    window: int = 12
) -> Tuple[np.ndarray, np.ndarray]:
    df = df.sort_values('time').reset_index(drop=True)
    X, y = [], []

    for i in range(window, len(df)):
        sequence = df.loc[i-window:i-1, feature_cols].values
        target = df.loc[i, label_col]
        X.append(sequence)
        y.append(target)

    return np.array(X), np.array(y)


def prepare_transformer_data(
    df: pd.DataFrame,
    feature_cols: list,
    label_col: str = 'spi_class',
    sequence_window: int = 12,
    test_ratio: float = 0.2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_seq, y_seq = build_sequences(df.copy(), feature_cols, label_col, sequence_window)
    split_idx = int(len(X_seq) * (1 - test_ratio))

    X_train = X_seq[:split_idx]
    X_test = X_seq[split_idx:]
    y_train = y_seq[:split_idx]
    y_test = y_seq[split_idx:]

    print(f"Transformer sequences created: train={len(X_train)}, test={len(X_test)}")

    return X_train, X_test, y_train, y_test
