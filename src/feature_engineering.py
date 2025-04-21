import pandas as pd

FEATURE_COLS = ['u10', 'v10', 'si10', 'd2m', 't2m', 'msl', 'tp', 'nao', 'soi', 'oni']

def add_lagged_statistics(df: pd.DataFrame, window: int, columns: list[str] = FEATURE_COLS) -> pd.DataFrame:
    """
    Add rolling statistical features (mean, min, max) using lagged values.
    
    Parameters:
        df: DataFrame with climate/index features
        window: Rolling window size (e.g. 3, 6, 12)
        columns: List of columns to apply

    Returns:
        DataFrame with new features added
    """
    for col in columns:
        df[f'{col}_mean_last_{window}'] = df[col].shift(1).rolling(window=window).mean()
        df[f'{col}_min_last_{window}'] = df[col].shift(1).rolling(window=window).min()
        df[f'{col}_max_last_{window}'] = df[col].shift(1).rolling(window=window).max()
    return df


def add_lagged_features(df: pd.DataFrame, lags: int, columns: list[str] = FEATURE_COLS) -> pd.DataFrame:
    """
    Add lagged versions of each feature up to a specified lag count.
    
    Parameters:
        df: Input DataFrame
        lags: Number of months to shift
        columns: Columns to apply lags to

    Returns:
        DataFrame with lagged features
    """
    for col in columns:
        for lag in range(1, lags + 1):
            df[f'{col}_lag_{lag}'] = df[col].shift(lag)
    return df

def get_season(month):
    if month in [12, 1, 2]:
        return 1  # Winter
    elif month in [3, 4, 5]:
        return 2  # Spring
    elif month in [6, 7, 8]:
        return 3  # Summer
    else:
        return 4  # Autumn




def generate_features_for_tree_models(df: pd.DataFrame, label_func=None, label_name='SPI', drop_tp=True) -> pd.DataFrame:
    """
    Full feature engineering pipeline for tree-based models.

    Parameters:
        df: Input DataFrame with base variables
        label_func: Function to convert 'tp' to label (e.g. SPI or SPI class)
        label_name: Column name for label
        drop_tp: Whether to drop raw 'tp' after SPI labeling

    Returns:
        Feature-rich DataFrame, ready for ML training
    """
    df = df.copy()

    for window in [3, 6, 9, 12]:
        df = add_lagged_statistics(df, window=window)

    df = add_lagged_features(df, lags=12)
    
    df['year'] = df['time'].dt.year
    df['month'] = df['time'].dt.month
    df['season'] = df['month'].apply(get_season)
    df = df.drop(columns='time')  

    if drop_tp and 'tp' in df.columns:
        df.drop(columns=['tp'], inplace=True)

    return df.dropna()
