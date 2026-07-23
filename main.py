"""
Run the complete drought classification pipeline.

This script loads and preprocesses climate and climate index data,
generates features for machine learning models, trains and evaluates
all classifiers for each province, and saves the resulting metrics,
confusion matrices, and optimized hyperparameters.
"""

import pandas as pd

from src.preprocess import (
    generate_monthly_column_names,
    filter_by_province,
    load_climate_data,
    load_province_geometries,
    merge_indices_to_climate,
    transform_index_df,
)

from src.spi import calculate_spi, classify_spi
from src.feature_engineering import generate_features_for_tree_models
from src.prepare_training_data import prepare_transformer_inputs
from src.dt import train_decision_tree_for_province
from src.rf import train_random_forest_for_province
from src.adaboost import train_adaboost_for_province
from src.transformer_model import train_transformer_for_province

PROVINCES = {
    "Gilan": 3,
    "Golestan": 9,
    "Mazandaran": 15,
}

FEATURE_COLUMNS = [
    "u10",
    "v10",
    "si10",
    "d2m",
    "t2m",
    "msl",
    "nao",
    "soi",
    "oni",
]

SEQUENCE_WINDOW = 12
TEST_RATIO = 0.2
NORMALIZE = True

TREE_MODELS = (
    train_decision_tree_for_province,
    train_random_forest_for_province,
    train_adaboost_for_province,
)


def train_transformer_pipeline(
    df: pd.DataFrame,
    province_name: str,
) -> None:
    """
    Prepare sequential training data and train the Transformer model
    for a single province.

    Parameters
    ----------
    df : pd.DataFrame
        Province dataset containing climate variables and target labels.

    province_name : str
        Name of the province.
    """

    df = df.dropna().copy()

    X_train, X_test, y_train, y_test = prepare_transformer_inputs(
        df=df,
        feature_cols=FEATURE_COLUMNS,
        label_col="spi_class",
        sequence_window=SEQUENCE_WINDOW,
        test_ratio=TEST_RATIO,
        normalize=NORMALIZE,
    )

    train_transformer_for_province(
        province_name=province_name,
        X_seq=X_train,
        y_seq=y_train,
        X_test=X_test,
        y_test=y_test,
    )


def main():
    """
    Execute the complete training pipeline for all provinces and models.
    """
    # Load and preprocess climate data
    df = load_climate_data("data/monthly_data.nc")
    provinces = load_province_geometries("data/ir.shp", PROVINCES)

    province_data = {}

    for province in PROVINCES:
        province_df = filter_by_province(df, provinces[province])
        province_df = calculate_spi(province_df)
        province_df["spi_class"] = province_df["spi"].apply(classify_spi)

        province_data[province] = province_df

    # Load and transform climate indices
    nao = pd.read_csv("data/NAO.csv", header=None, skiprows=1)
    soi = pd.read_csv("data/SOI.csv", header=None)
    oni = pd.read_csv("data/ONI.csv", header=None, skiprows=1)

    nao.columns = generate_monthly_column_names("nao")
    soi.columns = generate_monthly_column_names("soi")
    oni.columns = generate_monthly_column_names("oni")

    nao_t = transform_index_df(nao, "nao")
    soi_t = transform_index_df(soi, "soi")
    oni_t = transform_index_df(oni, "oni")

    for province, province_df in province_data.items():
        province_data[province] = merge_indices_to_climate(
            province_df,
            nao_t,
            soi_t,
            oni_t,
        )

    # Generate engineered features for tree-based models
    tree_data = {}

    for province, df in province_data.items():
        tree_data[province] = generate_features_for_tree_models(df)

    # Train tree-based models
    for trainer in TREE_MODELS:
        for province, df in tree_data.items():
            trainer(df, province)

    # Train Transformer model
    for province, df in province_data.items():
        train_transformer_pipeline(df, province)


if __name__ == "__main__":
    main()
