import pandas as pd
import numpy as np
from typing import Tuple


def split_by_time(
    df: pd.DataFrame,
    label_col: str = 'spi_class',
    test_start: str = '2015-01-01',
    drop_columns: list = ['time', 'province']
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets based on time.
    Returns: X_train, X_test, y_train, y_test
    """
    df = df.sort_values('time')
    train_df = df[df['time'] < test_start]
    test_df  = df[df['time'] >= test_start]

    X_train = train_df.drop(columns=drop_columns + [label_col], errors='ignore')
    y_train = train_df[label_col]

    X_test = test_df.drop(columns=drop_columns + [label_col], errors='ignore')
    y_test = test_df[label_col]

    print("Train class counts:\n", y_train.value_counts().sort_index())
    print("Test class counts:\n", y_test.value_counts().sort_index())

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
    """
    Convert a DataFrame into fixed-length sequences for Transformer training.
    """
    df = df.sort_values('time').reset_index(drop=True)
    X, y = [], []

    for i in range(window, len(df)):
        sequence = df.loc[i-window:i-1, feature_cols].values
        target = df.loc[i, label_col]
        X.append(sequence)
        y.append(target)

    return np.array(X), np.array(y)

def prepare_all_provinces(
    data_dict: dict,
    feature_cols: list[str],
    label_col: str = 'spi_class',
    test_start: str = '2015-01-01',
    sequence_window: int = 12
) -> dict:
    """
    Prepare training data for all provinces, for both tree and transformer models.

    Parameters:
        data_dict: dict like {'Gilan': df_gilan, 'Golestan': df_golestan, 'Mazandaran': df_mazandaran}
        feature_cols: list of columns to use for sequence input
        label_col: target column name
        test_start: time split for train/test
        sequence_window: number of time steps per input sequence

    Returns:
        Dictionary of results for each province:
            {
                'Gilan': {
                    'tree': (X_train, X_test, y_train, y_test),
                    'transformer': (X_seq_train, X_seq_test, y_seq_train, y_seq_test)
                },
                ...
            }
    """
    results = {}

    for name, df in data_dict.items():
        print(f"\n📍 Processing: {name}")

        # --- Tree model ---
        tree_data = prepare_tree_model_data(df.copy(), test_start=test_start, label_col=label_col)

        # --- Transformer model ---
        X_seq, y_seq = build_sequences(df.copy(), feature_cols=feature_cols, label_col=label_col, window=sequence_window)
        split_idx = int(len(X_seq) * 0.8)
        transformer_data = (
            X_seq[:split_idx], X_seq[split_idx:],
            y_seq[:split_idx], y_seq[split_idx:]
        )

        results[name] = {
            'tree': tree_data,
            'transformer': transformer_data
        }

    return results
