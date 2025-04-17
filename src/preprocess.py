import geopandas as gpd
import pandas as pd
import xarray as xr
from shapely.geometry import Point
import pandas as pd


def load_climate_data(nc_path: str) -> pd.DataFrame:
    """
    Load NetCDF data and return a cleaned DataFrame with temperature and precipitation converted.
    """
    ds = xr.open_dataset(nc_path)
    df = ds.to_dataframe().reset_index()

    # Drop invalid or unnecessary data
    df.dropna(inplace=True)
    df.drop(columns='expver', inplace=True, errors='ignore')

    # Unit conversions
    df['tp'] *= 1000           # Convert from m to mm
    df['t2m'] -= 273.15        # Convert K to °C
    df['d2m'] -= 273.15        # Convert K to °C

    return df


def load_province_geometries(shapefile_path: str, indices: dict) -> dict:
    """
    Load province geometries from a shapefile and return a dictionary mapping names to shapes.
    
    Parameters:
        shapefile_path: Path to Iran shapefile.
        indices: Dictionary of province name -> index in shapefile.

    Returns:
        Dictionary of province name -> geometry
    """
    gdf = gpd.read_file(shapefile_path)
    provinces = {
        name: gdf.iloc[idx].geometry
        for name, idx in indices.items()
    }
    return provinces


def filter_by_province(df: pd.DataFrame, geometry) -> pd.DataFrame:
    """
    Filter points that fall within the specified geometry (province).
    """
    geometry_points = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]
    geo_df = gpd.GeoDataFrame(df.copy(), geometry=geometry_points)
    # geo_df = geo_df.set_crs(gdf.crs, allow_override=True)  # Uncomment if needed
    return geo_df[geo_df.within(geometry)]


def create_col_name(attr: str) -> list:
    return ['year'] + [f'{attr}_{i}' for i in range(1, 13)]

def transform_index_df(df: pd.DataFrame, colname: str) -> pd.DataFrame:
    """
    Convert wide-format index dataframe (year + 12 months) to long format with monthly datetime.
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
    Merge multiple index time series into the climate dataframe using the 'time' column.
    """
    df = df_climate.drop(columns=['geometry', 'spi'], errors='ignore')
    for index_df in indices:
        df = pd.merge(df, index_df, on='time', how='left')
    return df
