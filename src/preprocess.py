"""
Utility functions for loading, preprocessing, and integrating climate data,
climate indices, and province geometries used in the drought classification pipeline.
"""
import geopandas as gpd
import pandas as pd
import xarray as xr

from shapely.geometry import Point

METERS_TO_MILLIMETERS = 1000
KELVIN_TO_CELSIUS = 273.15


def load_climate_data(nc_path: str) -> pd.DataFrame:
    """
    Load ERA5 climate data from a NetCDF file.

    The dataset is converted to a pandas DataFrame, missing values and
    unused variables are removed, and climate variables are converted to
    their appropriate units.

    Parameters
    ----------
    nc_path : str
        Path to the ERA5 NetCDF file.

    Returns
    -------
    pd.DataFrame
        Cleaned climate observations with precipitation in millimeters
        and temperatures in degrees Celsius.
    """
    with xr.open_dataset(nc_path) as ds:
        df = ds.to_dataframe().reset_index()
    
    # Drop invalid or unnecessary data
    df.dropna(inplace=True)
    df.drop(columns='expver', inplace=True, errors='ignore')

    # Convert ERA5 units to commonly used meteorological units.
    df['tp'] *= METERS_TO_MILLIMETERS     # Convert from m to mm
    df['t2m'] -= KELVIN_TO_CELSIUS        # Convert K to °C
    df['d2m'] -= KELVIN_TO_CELSIUS        # Convert K to °C

    return df


def load_province_geometries(shapefile_path: str, indices: dict[str, int]) -> dict[str, object]:
    """
    Load province geometries from a shapefile.

    Parameters
    ----------
    shapefile_path : str
        Path to the province shapefile.

    indices : dict[str, int]
        Mapping from province names to row indices in the shapefile.

    Returns
    -------
    dict
        Dictionary mapping province names to their geometries.
    """
    gdf = gpd.read_file(shapefile_path)
    
    provinces = {
        name: gdf.iloc[idx].geometry
        for name, idx in indices.items()
    }
    
    return provinces


def filter_by_province(df: pd.DataFrame, geometry) -> pd.DataFrame:
    """
    Filter climate observations to those located within a province.

    Parameters
    ----------
    df : pd.DataFrame
        Climate observations containing latitude and longitude columns.

    geometry
        Province boundary geometry.

    Returns
    -------
    pd.DataFrame
        Climate observations located inside the specified province.
    """
    geometry_points = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]
    geo_df = gpd.GeoDataFrame(df.copy(), geometry=geometry_points)
    
    return geo_df[geo_df.within(geometry)]


def generate_monthly_column_names(attr: str) -> list:
    """
    Generate column names for a climate index dataset.

    Parameters
    ----------
    attr : str
        Prefix used for the monthly columns (e.g. "NAO").

    Returns
    -------
    list[str]
        Column names in the format:

        year, <attr>_1, ..., <attr>_12
    """
    return ['year'] + [f'{attr}_{i}' for i in range(1, 13)]


def transform_index_df(df: pd.DataFrame, colname: str) -> pd.DataFrame:
    """
    Convert a wide-format climate index table into a monthly time series.

    Expected input format

        year | NAO_1 | NAO_2 | ... | NAO_12

    Parameters
    ----------
    df : pd.DataFrame
        Climate index values in wide format.

    colname : str
        Name of the climate index (e.g. "NAO", "SOI", or "ONI").

    Returns
    -------
    pd.DataFrame
        Monthly time series containing two columns:
        'time' and the climate index values.
    """

    rows = []
    
    for _, row in df.iterrows():
        year = int(row['year'])
        
        for month in range(1, 13):
            time = pd.to_datetime(f'{year}-{month:02d}-01')
            value = row[f'{colname}_{month}']
            rows.append({'time': time, colname: value})
            
    return pd.DataFrame(rows)


def merge_indices_to_climate(df_climate: pd.DataFrame, *indices: pd.DataFrame) -> pd.DataFrame:
    """
    Merge one or more climate index time series with the climate dataset.

    Parameters
    ----------
    df_climate : pd.DataFrame
        Climate observations.

    *indices : pd.DataFrame
        One or more climate index DataFrames containing a 'time' column.

    Returns
    -------
    pd.DataFrame
        Climate observations enriched with the supplied climate indices.
    """
    df = df_climate.drop(columns=['geometry', 'spi'], errors='ignore')
    
    for index_df in indices:
        df = pd.merge(df, index_df, on='time', how='left')
        
    return df
