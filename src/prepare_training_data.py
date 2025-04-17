import pandas as pd
import numpy as np
from typing import Tuple


def split_by_time(
    df: pd.DataFrame,
    label_col: str = 'spi_class',
    test_start: str = '2015-01-01',
    drop_columns: list = ['time', 'province']
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = df.sort_values('time')
    train_df = df[df['time'] < test_start]
    test_df  = df[df['time'] >= test_start]

    X_train = train_df.drop(columns=drop_columns + [label_col], errors='ignore')
    y_train = train_df[label_col]

    X_test = test_df.drop(columns=drop_columns + [label_col], errors='ignore')
    y_test = test_df[label_col]

    print(f"Train class counts:\n{y_train.value_counts().sort_index()}")
    print(f"Test class counts:\n{y_test.value_counts().sort_index()}")

    return X_train, X_test, y_train, y_test


def drop_feature_engineering_nans(df: pd.DataFrame, label_col: str = 'spi_class') -> pd.DataFrame:
    initial = len(df)
    df = df.dropna()
    print(f"Dropped {initial - len(df)} rows due to lag/rolling NaNs")
    return df


def prepare_tree_model_data(
    df: pd.DataFrame,
    test_start: str = '2015-01-01',
    label_col: str = 'spi_class'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = drop_feature_engineering_nans(df, label_col=label_col)
    return split_by_time(df, label_col=label_col, test_start=test_start)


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
