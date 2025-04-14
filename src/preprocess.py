import geopandas as gpd
import pandas as pd
import xarray as xr
from shapely.geometry import Point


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
