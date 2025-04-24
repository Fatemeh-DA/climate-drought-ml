import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple

def build_sequences_by_location(
    df: pd.DataFrame,
    feature_cols: list,
    label_col: str = 'spi_class',
    window: int = 12
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build sequences grouped by (longitude, latitude) for transformer input.
    """
    X, y = [], []
    for (lon, lat), group in df.groupby(['longitude', 'latitude']):
        group = group.sort_values('time').reset_index(drop=True)
        for i in range(window, len(group)):
            seq = group.loc[i-window:i-1, feature_cols].values
            target = group.loc[i, label_col]
            X.append(seq)
            y.append(target)
    return np.array(X), np.array(y)


def prepare_transformer_inputs(
    df: pd.DataFrame,
    feature_cols: list,
    label_col: str = 'spi_class',
    sequence_window: int = 12,
    test_ratio: float = 0.2,
    normalize: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Full pipeline: build sequences, normalize, split train/test.
    """
    X_seq, y_seq = build_sequences_by_location(df, feature_cols, label_col, window=sequence_window)

    if normalize:
        shape = X_seq.shape
        X_seq_flat = X_seq.reshape(-1, len(feature_cols))  # flatten
        scaler = StandardScaler()
        X_seq_scaled = scaler.fit_transform(X_seq_flat)
        X_seq = X_seq_scaled.reshape(shape)  # restore shape

    # Time-based split (assumes sequences are ordered)
    split_idx = int(len(X_seq) * (1 - test_ratio))
    X_train = X_seq[:split_idx]
    X_test = X_seq[split_idx:]
    y_train = y_seq[:split_idx]
    y_test = y_seq[split_idx:]

    print(f"✅ Prepared sequences: train={len(X_train)}, test={len(X_test)}")

    return X_train, X_test, y_train, y_test
