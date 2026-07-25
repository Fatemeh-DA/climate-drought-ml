"""
Functions for computing the Standardized Precipitation Index (SPI)
and classifying drought severity.
"""

from scipy.stats import gamma, norm
import numpy as np
import pandas as pd

MIN_PRECIPITATION = 0.1

SPI_MIN = -3.0
SPI_MAX = 3.0


def calculate_spi_for_series(precip: pd.Series) -> pd.Series:
    """
    Calculate the Standardized Precipitation Index (SPI) for a
    single precipitation time series.

    The precipitation series is fitted to a Gamma distribution,
    transformed to cumulative probabilities, and mapped to the
    standard normal distribution.

    Very small precipitation values are replaced with 0.1 mm
    because the Gamma distribution is undefined at zero.

    Parameters
    ----------
    precip : pd.Series
        Monthly precipitation observations.

    Returns
    -------
    pd.Series
        SPI values for the input time series.
    """
    precip = precip.copy()

    # Gamma distribution is undefined for zero precipitation.
    precip[precip < MIN_PRECIPITATION] = MIN_PRECIPITATION

    # Fit gamma distribution
    shape, loc, scale = gamma.fit(precip, floc=0)
    cdf = gamma.cdf(precip, a=shape, loc=loc, scale=scale)

    # Convert to standard normal (z)
    spi = norm.ppf(cdf)
    spi = np.clip(spi, SPI_MIN, SPI_MAX)  # optional: clip to valid SPI range

    return spi


def calculate_spi(
    df: pd.DataFrame,
    group_cols: tuple[str, str] = ("longitude", "latitude"),
    value_col: str = "tp",
) -> pd.DataFrame:
    """
    Calculate the Standardized Precipitation Index (SPI) for each
    spatial location.

    SPI is computed independently for each longitude–latitude pair.

    Parameters
    ----------
    df : pd.DataFrame
        Climate observations containing precipitation values.

    group_cols : tuple[str, ...], optional
        Columns defining independent spatial locations.

    value_col : str, optional
        Name of the precipitation column.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with an additional "spi" column.
    """
    df = df.copy()

    df["spi"] = df.groupby(list(group_cols))[value_col].transform(
        calculate_spi_for_series
    )

    return df


def classify_spi(spi: float) -> int:
    """
    Classify an SPI value into one of seven drought severity classes.

    Parameters
    ----------
    spi : float
        Standardized Precipitation Index value.

    Returns
    -------
    int
        Integer label representing drought severity.

        0 : Extremely Dry
        1 : Severely Dry
        2 : Moderately Dry
        3 : Near Normal
        4 : Moderately Wet
        5 : Severely Wet
        6 : Extremely Wet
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
