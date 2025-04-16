from scipy.stats import gamma, norm
import numpy as np
import pandas as pd


def calculate_spi_for_series(precip: pd.Series) -> pd.Series:
    """
    Calculate SPI for a single time series using gamma distribution.
    Handles zero precipitation values.
    """
    precip = precip.copy()
    precip[precip < 0.1] = 0.1  # avoid zero values (gamma is undefined at 0)

    # Fit gamma distribution
    shape, loc, scale = gamma.fit(precip, floc=0)
    cdf = gamma.cdf(precip, a=shape, loc=loc, scale=scale)

    # Convert to standard normal (z)
    spi = norm.ppf(cdf)
    spi = np.clip(spi, -3, 3)  # optional: clip to valid SPI range

    return spi


def calculate_spi(df: pd.DataFrame, group_cols=['longitude', 'latitude'], value_col='tp') -> pd.DataFrame:
    """
    Calculate SPI for each (longitude, latitude) location over time.

    Parameters:
        df: input DataFrame with columns: time, longitude, latitude, and precipitation
        group_cols: columns to group by (default: longitude & latitude)
        value_col: name of the precipitation column

    Returns:
        DataFrame with an added 'spi' column
    """
    df = df.copy()
    df['spi'] = df.groupby(group_cols)[value_col].transform(calculate_spi_for_series)
    return df

def classify_spi(spi: float) -> int:
    """
    Classify SPI into 7 standard categories.
    
    Returns:
        int: Drought category label (0–6)
    """
    if spi >= 2.0:
        return 6  # Extremely Wet
    elif spi >= 1.5:
        return 5  # Severely Wet
    elif spi >= 1.0:
        return 4  # Moderately Wet
    elif spi > -1.0:
        return 3  # Near Normal
    elif spi >= -1.5:
        return 2  # Moderately Dry
    elif spi >= -2.0:
        return 1  # Severely Dry
    else:
        return 0  # Extremely Dry
