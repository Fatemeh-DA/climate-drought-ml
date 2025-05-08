# %% Imports
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.preprocess import (
    load_climate_data, load_province_geometries, filter_by_province,
    create_col_name, transform_index_df, merge_indices_to_climate
)
from src.spi import calculate_spi, classify_spi
from src.feature_engineering import generate_features_for_tree_models
from src.prepare_training_data import prepare_transformer_inputs
from src.dt import train_decision_tree_for_province
from src.rf import train_random_forest_for_province
from src.adaboost import train_adaboost_for_province
from src.transformer_model import train_transformer_for_province

# %% Load and preprocess climate data
df = load_climate_data('data/monthly_data.nc')
province_indices = {'Gilan': 3, 'Golestan': 9, 'Mazandaran': 15}
provinces = load_province_geometries('data/ir.shp', province_indices)

gilan_df = filter_by_province(df, provinces['Gilan'])
golestan_df = filter_by_province(df, provinces['Golestan'])
mazandaran_df = filter_by_province(df, provinces['Mazandaran'])

gilan = calculate_spi(gilan_df)
golestan = calculate_spi(golestan_df)
mazandaran = calculate_spi(mazandaran_df)

gilan['spi_class'] = gilan['spi'].apply(classify_spi)
golestan['spi_class'] = golestan['spi'].apply(classify_spi)
mazandaran['spi_class'] = mazandaran['spi'].apply(classify_spi)

# %% Load and transform climate indices
nao = pd.read_csv('data/NAO.csv', header=None, skiprows=1)
soi = pd.read_csv('data/SOI.csv', header=None)
oni = pd.read_csv('data/ONI.csv', header=None, skiprows=1)

nao.columns = create_col_name('nao')
soi.columns = create_col_name('soi')
oni.columns = create_col_name('oni')

nao_t = transform_index_df(nao, 'nao')
soi_t = transform_index_df(soi, 'soi')
oni_t = transform_index_df(oni, 'oni')

gilan_final = merge_indices_to_climate(gilan, nao_t, soi_t, oni_t)
golestan_final = merge_indices_to_climate(golestan, nao_t, soi_t, oni_t)
mazandaran_final = merge_indices_to_climate(mazandaran, nao_t, soi_t, oni_t)

# %% Feature engineering
gilan_ready = generate_features_for_tree_models(gilan_final, label_func=classify_spi, label_name='spi_class')
golestan_ready = generate_features_for_tree_models(golestan_final, label_func=classify_spi, label_name='spi_class')
mazandaran_ready = generate_features_for_tree_models(mazandaran_final, label_func=classify_spi, label_name='spi_class')

# %% Decision Tree
train_decision_tree_for_province(gilan_ready, "Gilan")
train_decision_tree_for_province(golestan_ready, "Golestan")
train_decision_tree_for_province(mazandaran_ready, "Mazandaran")

# %% Random Forest
train_random_forest_for_province(gilan_ready, "Gilan")
train_random_forest_for_province(golestan_ready, "Golestan")
train_random_forest_for_province(mazandaran_ready, "Mazandaran")

# %% Transformer - Gilan
gilan_final.dropna(inplace=True)
feature_cols = ['u10', 'v10', 'si10', 'd2m', 't2m', 'msl', 'nao', 'soi', 'oni']

X_train, X_test, y_train, y_test = prepare_transformer_inputs(
    df=gilan_final,
    feature_cols=feature_cols,
    label_col='spi_class',
    sequence_window=12,
    test_ratio=0.2,
    normalize=True
)

train_transformer_for_province(
    name="Gilan",
    X_seq=X_train,
    y_seq=y_train,
    X_test=X_test,
    y_test=y_test,
    n_trials=30
)

# %% Transformer - Golestan
golestan_final.dropna(inplace=True)

X_train, X_test, y_train, y_test = prepare_transformer_inputs(
    df=golestan_final,
    feature_cols=feature_cols,
    label_col='spi_class',
    sequence_window=12,
    test_ratio=0.2,
    normalize=True
)

train_transformer_for_province(
    name="Golestan",
    X_seq=X_train,
    y_seq=y_train,
    X_test=X_test,
    y_test=y_test,
    n_trials=30
)

# %% Transformer - Mazandaran
mazandaran_final.dropna(inplace=True)

X_train, X_test, y_train, y_test = prepare_transformer_inputs(
    df=mazandaran_final,
    feature_cols=feature_cols,
    label_col='spi_class',
    sequence_window=12,
    test_ratio=0.2,
    normalize=True
)

train_transformer_for_province(
    name="Mazandaran",
    X_seq=X_train,
    y_seq=y_train,
    X_test=X_test,
    y_test=y_test,
    n_trials=30
)

# %% AdaBoost
train_adaboost_for_province(gilan_ready, "Gilan")
train_adaboost_for_province(golestan_ready, "Golestan")
train_adaboost_for_province(mazandaran_ready, "Mazandaran")
