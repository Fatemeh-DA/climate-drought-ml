"""
Feature engineering utilities for climate variables and climate indices
used by the tree-based drought classification models.
"""

import pandas as pd

FEATURE_COLUMNS = (
    "u10",
    "v10",
    "si10",
    "d2m",
    "t2m",
    "msl",
    "tp",
    "nao",
    "soi",
    "oni",
)


def add_lagged_statistics(
    df: pd.DataFrame, window: int, columns: tuple[str, ...] = FEATURE_COLUMNS
) -> pd.DataFrame:
    """
    Generate rolling statistical features from lagged observations.

    For each feature, rolling mean, minimum, and maximum values are
    computed using only previous observations.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing climate variables and climate indices.

    window : int
        Rolling window size in months.

    columns : tuple[str, ...], optional
        Columns for which rolling statistics are generated.

    Returns
    -------
    pd.DataFrame
        DataFrame with additional rolling statistical features.
    """
    for col in columns:
        lagged = df[col].shift(1)

        df[f"{col}_mean_last_{window}"] = lagged.rolling(window=window).mean()
        df[f"{col}_min_last_{window}"] = lagged.rolling(window=window).min()
        df[f"{col}_max_last_{window}"] = lagged.rolling(window=window).max()

    return df


def add_lagged_features(
    df: pd.DataFrame, lags: int, columns: tuple[str, ...] = FEATURE_COLUMNS
) -> pd.DataFrame:
    """
    Generate lagged versions of the selected features.

    For each feature, lagged values from 1 to `lags` months are created.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing climate variables and climate indices.

    lags : int
        Maximum lag (in months) to generate.

    columns : tuple[str, ...], optional
        Columns for which lagged features are created.

    Returns
    -------
    pd.DataFrame
        DataFrame with additional lagged features.
    """
    for col in columns:

        for lag in range(1, lags + 1):
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)

    return df


def get_season(month: int) -> int:
    """
    Convert a calendar month to a seasonal label.

    Parameters
    ----------
    month : int
        Month number (1-12).

    Returns
    -------
    int
        Season label.

        1 : Winter
        2 : Spring
        3 : Summer
        4 : Autumn
    """
    if month in (12, 1, 2):
        return 1  # Winter

    elif month in (3, 4, 5):
        return 2  # Spring

    elif month in (6, 7, 8):
        return 3  # Summer

    else:
        return 4  # Autumn


def generate_features_for_tree_models(
    df: pd.DataFrame, drop_tp: bool = True
) -> pd.DataFrame:
    """
    Generate engineered features for tree-based machine learning models.

    The pipeline creates rolling statistical features, lagged features,
    calendar-based features, and removes rows containing missing values.

    Parameters
    ----------
    df : pd.DataFrame
        Input climate dataset.

    drop_tp : bool, optional
        Whether to remove the raw precipitation column after feature
        generation.

    Returns
    -------
    pd.DataFrame
        Feature-engineered dataset ready for model training.
    """
    df = df.copy()

    for window in (3, 6, 9, 12):
        df = add_lagged_statistics(df, window=window)

    df = add_lagged_features(df, lags=12)

    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    df["season"] = df["month"].apply(get_season)
    df.drop(columns=["time"], inplace=True)

    if drop_tp and "tp" in df.columns:
        df.drop(columns=["tp"], inplace=True)

    df = df.dropna()

    return df
