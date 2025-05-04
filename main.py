#preprocess.y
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

#prepare_training_data.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple

def build_sequences_by_location(
    df: pd.DataFrame,
    feature_cols: list,
    label_col: str = 'spi_class',
    window: int = 12
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build sequences grouped by (longitude, latitude) for transformer input.
    """
    X, y = [], []
    for (lon, lat), group in df.groupby(['longitude', 'latitude']):
        group = group.sort_values('time').reset_index(drop=True)
        for i in range(window, len(group)):
            seq = group.loc[i-window:i-1, feature_cols].values
            target = group.loc[i, label_col]
            X.append(seq)
            y.append(target)
    return np.array(X), np.array(y)


def prepare_transformer_inputs(
    df: pd.DataFrame,
    feature_cols: list,
    label_col: str = 'spi_class',
    sequence_window: int = 12,
    test_ratio: float = 0.2,
    normalize: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Full pipeline: build sequences, normalize, split train/test.
    """
    X_seq, y_seq = build_sequences_by_location(df, feature_cols, label_col, window=sequence_window)

    if normalize:
        shape = X_seq.shape
        X_seq_flat = X_seq.reshape(-1, len(feature_cols))  # flatten
        scaler = StandardScaler()
        X_seq_scaled = scaler.fit_transform(X_seq_flat)
        X_seq = X_seq_scaled.reshape(shape)  # restore shape

    # Time-based split (assumes sequences are ordered)
    split_idx = int(len(X_seq) * (1 - test_ratio))
    X_train = X_seq[:split_idx]
    X_test = X_seq[split_idx:]
    y_train = y_seq[:split_idx]
    y_test = y_seq[split_idx:]

    print(f"✅ Prepared sequences: train={len(X_train)}, test={len(X_test)}")

    return X_train, X_test, y_train, y_test

#feature_engineering.py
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
#rf.py
import optuna
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import StratifiedKFold, train_test_split

def train_random_forest_for_province(df, province_name):
    print(f"\n🌲 Training Random Forest for {province_name}")

    X = df.drop(columns=['spi_class'])
    y = df['spi_class']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Drop non-numeric cols like 'time' if still there
    drop_cols = ['time', 'province', 'location']
    X_train = X_train.drop(columns=[col for col in drop_cols if col in X_train.columns], errors='ignore')
    X_test = X_test.drop(columns=[col for col in drop_cols if col in X_test.columns], errors='ignore')

    # === Optuna tuning ===
    def objective(trial):
        model = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 300, step=50),
            max_depth=trial.suggest_int("max_depth", 10, 40, step=5),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 4),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        )
        scores = cross_val_score(
            model, X_train, y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="f1_macro", n_jobs=-1
        )
        return np.mean(scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50)
    best_params = study.best_params
    print("✅ Best Params:", best_params)

    # Save params
    pd.DataFrame([best_params]).to_csv(f"results/rf_{province_name}_best_params.csv", index=False)

    # === Train best model ===
    model = RandomForestClassifier(**best_params, class_weight="balanced", random_state=42)

    # === Cross-validation metrics ===
    cv_metrics = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for i, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
        model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        y_pred_val = model.predict(X_train.iloc[val_idx])
        cv_metrics.append({
            "province": province_name,
            "model": "RandomForest",
            "fold": i,
            "type": "cv",
            "accuracy": accuracy_score(y_train.iloc[val_idx], y_pred_val),
            "f1_macro": f1_score(y_train.iloc[val_idx], y_pred_val, average='macro'),
            "f1_weighted": f1_score(y_train.iloc[val_idx], y_pred_val, average='weighted'),
            "precision_macro": precision_score(y_train.iloc[val_idx], y_pred_val, average='macro'),
            "recall_macro": recall_score(y_train.iloc[val_idx], y_pred_val, average='macro')
        })

    # === Train full model and evaluate on test set ===
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)

    test_metrics = {
        "province": province_name,
        "model": "RandomForest",
        "fold": "test",
        "type": "test",
        "accuracy": accuracy_score(y_test, y_pred_test),
        "f1_macro": f1_score(y_test, y_pred_test, average='macro'),
        "f1_weighted": f1_score(y_test, y_pred_test, average='weighted'),
        "precision_macro": precision_score(y_test, y_pred_test, average='macro'),
        "recall_macro": recall_score(y_test, y_pred_test, average='macro')
    }

    # Save metrics
    all_results = pd.DataFrame(cv_metrics + [test_metrics])
    all_results.to_csv(f"results/rf_{province_name}_results.csv", index=False)

    # === Save Confusion Matrix ===
    cm = confusion_matrix(y_test, y_pred_test, labels=sorted(y.unique()))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=sorted(y.unique()))

    # Save matrix as text and plot
    with open(f"results/cm_rf_{province_name}.txt", "w") as f:
        f.write(f"{cm}")
    disp.plot(cmap='Greens', ax=ax, values_format='d')
    plt.title(f"Confusion Matrix - RF ({province_name})")
    plt.tight_layout()
    plt.savefig(f"results/confusion_matrix_rf_{province_name}.png", dpi=300)
    plt.close()

    print(f"📊 Finished: {province_name} ✅")
# spi.py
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
#transformer.py
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
import optuna

os.makedirs("results", exist_ok=True)

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, d_model, num_classes, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.transformer(x)
        return self.classifier(x[:, -1, :])  # use last token


def compute_class_weights(y):
    classes = np.unique(y)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y)
    return torch.tensor(weights, dtype=torch.float)


def train_transformer_model(model, train_loader, val_loader, criterion, optimizer, device='cpu', epochs=20):
    best_f1 = 0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

        # Evaluate on validation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                preds = model(X_batch).argmax(dim=1).cpu().numpy()
                y_true.extend(y_batch.numpy())
                y_pred.extend(preds)

        f1 = f1_score(y_true, y_pred, average='macro')
        if f1 > best_f1:
            best_f1 = f1
            best_model_state = model.state_dict()

    model.load_state_dict(best_model_state)
    return model


def train_transformer_for_province(name, X_seq, y_seq, X_test, y_test, n_trials=30, device='cuda' if torch.cuda.is_available() else 'cpu'):
    print(f"\n🔁 Training Transformer for {name}")
    input_dim = X_seq.shape[2]
    num_classes = len(np.unique(y_seq))

    # === Optuna Hyperparameter Tuning ===
    def objective(trial):
        d_model = trial.suggest_categorical('d_model', [32, 64, 128])
        nhead = trial.suggest_categorical('nhead', [2, 4, 8])
        num_layers = trial.suggest_int('num_layers', 1, 3)
        dropout = trial.suggest_float('dropout', 0.1, 0.5)
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)

        model = TransformerClassifier(input_dim, d_model, num_classes, nhead, num_layers, dropout).to(device)
        weights = compute_class_weights(y_seq)
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        macro_scores = []

        for train_idx, val_idx in skf.split(X_seq, y_seq):
            train_ds = TensorDataset(torch.tensor(X_seq[train_idx], dtype=torch.float32),
                                     torch.tensor(y_seq[train_idx], dtype=torch.long))
            val_ds = TensorDataset(torch.tensor(X_seq[val_idx], dtype=torch.float32),
                                   torch.tensor(y_seq[val_idx], dtype=torch.long))

            train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=64)

            model = train_transformer_model(model, train_loader, val_loader, criterion, optimizer, device, epochs=15)

            y_true, y_pred = [], []
            with torch.no_grad():
                for Xb, yb in val_loader:
                    Xb = Xb.to(device)
                    preds = model(Xb).argmax(dim=1).cpu().numpy()
                    y_true.extend(yb.numpy())
                    y_pred.extend(preds)

            macro_scores.append(f1_score(y_true, y_pred, average='macro'))

        return np.mean(macro_scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    best_params = study.best_params
    print("✅ Best Transformer Params:", best_params)
    pd.DataFrame([best_params]).to_csv(f"results/transformer_{name}_best_params.csv", index=False)

    # === ⏱ CV with best hyperparameters (save per-fold metrics) ===
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_fold_metrics = []

    for fold_id, (train_idx, val_idx) in enumerate(skf.split(X_seq, y_seq), start=1):
        model = TransformerClassifier(input_dim, best_params['d_model'], num_classes,
                                      nhead=best_params['nhead'],
                                      num_layers=best_params['num_layers'],
                                      dropout=best_params['dropout']).to(device)

        weights = compute_class_weights(y_seq[train_idx])
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        optimizer = torch.optim.Adam(model.parameters(), lr=best_params['lr'])

        train_ds = TensorDataset(torch.tensor(X_seq[train_idx], dtype=torch.float32),
                                 torch.tensor(y_seq[train_idx], dtype=torch.long))
        val_ds = TensorDataset(torch.tensor(X_seq[val_idx], dtype=torch.float32),
                               torch.tensor(y_seq[val_idx], dtype=torch.long))

        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64)

        model = train_transformer_model(model, train_loader, val_loader, criterion, optimizer, device, epochs=15)

        y_true, y_pred = [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb = Xb.to(device)
                preds = model(Xb).argmax(dim=1).cpu().numpy()
                y_true.extend(yb.numpy())
                y_pred.extend(preds)

        fold_metrics = {
            "province": name,
            "model": "Transformer",
            "fold": fold_id,
            "type": "cv",
            "accuracy": accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average='macro'),
            "f1_weighted": f1_score(y_true, y_pred, average='weighted'),
            "precision_macro": precision_score(y_true, y_pred, average='macro'),
            "recall_macro": recall_score(y_true, y_pred, average='macro')
        }
        cv_fold_metrics.append(fold_metrics)

    pd.DataFrame(cv_fold_metrics).to_csv(f"results/transformer_{name}_cv_results.csv", index=False)

    # === Retrain on full train set ===
    final_model = TransformerClassifier(input_dim, best_params['d_model'], num_classes,
                                        nhead=best_params['nhead'],
                                        num_layers=best_params['num_layers'],
                                        dropout=best_params['dropout']).to(device)

    weights = compute_class_weights(y_seq)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(final_model.parameters(), lr=best_params['lr'])

    train_loader = DataLoader(TensorDataset(torch.tensor(X_seq, dtype=torch.float32),
                                            torch.tensor(y_seq, dtype=torch.long)), batch_size=64, shuffle=True)
    test_loader = DataLoader(TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                                           torch.tensor(y_test, dtype=torch.long)), batch_size=64)

    final_model = train_transformer_model(final_model, train_loader, test_loader, criterion, optimizer, device)

    # === Test Evaluation
    y_true, y_pred = [], []
    with torch.no_grad():
        for Xb, yb in test_loader:
            Xb = Xb.to(device)
            preds = final_model(Xb).argmax(dim=1).cpu().numpy()
            y_true.extend(yb.numpy())
            y_pred.extend(preds)

    test_metrics = {
        "province": name,
        "model": "Transformer",
        "fold": "test",
        "type": "test",
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average='macro'),
        "f1_weighted": f1_score(y_true, y_pred, average='weighted'),
        "precision_macro": precision_score(y_true, y_pred, average='macro'),
        "recall_macro": recall_score(y_true, y_pred, average='macro')
    }
    pd.DataFrame([test_metrics]).to_csv(f"results/transformer_{name}_results.csv", index=False)

    # === Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=sorted(np.unique(y_seq)))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=sorted(np.unique(y_seq)))
    with open(f"results/cm_transformer_{name}.txt", "w") as f:
        f.write(str(cm))
    disp.plot(cmap='Purples', ax=ax, values_format='d')
    plt.title(f"Confusion Matrix - Transformer ({name})")
    plt.tight_layout()
    plt.savefig(f"results/confusion_matrix_transformer_{name}.png", dpi=300)
    plt.close()

    print(f"📊 Finished Transformer for {name} ✅")

#dt.py
import optuna
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import StratifiedKFold, train_test_split

os.makedirs("results", exist_ok=True)

# === Function to run DT for one province ===
def train_decision_tree_for_province(df, province_name):
    print(f"\n🌱 Training Decision Tree for {province_name}")

    X = df.drop(columns=['spi_class'])
    y = df['spi_class']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Drop non-numeric cols like 'time' if still there
    drop_cols = ['time', 'province', 'location']
    X_train = X_train.drop(columns=[col for col in drop_cols if col in X_train.columns], errors='ignore')
    X_test = X_test.drop(columns=[col for col in drop_cols if col in X_test.columns], errors='ignore')

    # === Optuna tuning ===
    def objective(trial):
        model = DecisionTreeClassifier(
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
            max_depth=trial.suggest_int("max_depth", 3, 30),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
            class_weight="balanced",
            random_state=42
        )
        scores = cross_val_score(
            model, X_train, y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="f1_macro", n_jobs=-1
        )
        return np.mean(scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50)
    best_params = study.best_params
    print("✅ Best Params:", best_params)

    # Save params
    pd.DataFrame([best_params]).to_csv(f"results/dt_{province_name}_best_params.csv", index=False)

    # === Train best model ===
    model = DecisionTreeClassifier(**best_params, class_weight="balanced", random_state=42)

    # === Cross-validation metrics ===
    cv_metrics = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for i, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
        model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        y_pred_val = model.predict(X_train.iloc[val_idx])
        cv_metrics.append({
            "province": province_name,
            "model": "DecisionTree",
            "fold": i,
            "type": "cv",
            "accuracy": accuracy_score(y_train.iloc[val_idx], y_pred_val),
            "f1_macro": f1_score(y_train.iloc[val_idx], y_pred_val, average='macro'),
            "f1_weighted": f1_score(y_train.iloc[val_idx], y_pred_val, average='weighted'),
            "precision_macro": precision_score(y_train.iloc[val_idx], y_pred_val, average='macro'),
            "recall_macro": recall_score(y_train.iloc[val_idx], y_pred_val, average='macro')
        })

    # === Train full model and evaluate on test set ===
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)

    test_metrics = {
        "province": province_name,
        "model": "DecisionTree",
        "fold": "test",
        "type": "test",
        "accuracy": accuracy_score(y_test, y_pred_test),
        "f1_macro": f1_score(y_test, y_pred_test, average='macro'),
        "f1_weighted": f1_score(y_test, y_pred_test, average='weighted'),
        "precision_macro": precision_score(y_test, y_pred_test, average='macro'),
        "recall_macro": recall_score(y_test, y_pred_test, average='macro')
    }

    # Save metrics
    all_results = pd.DataFrame(cv_metrics + [test_metrics])
    all_results.to_csv(f"results/dt_{province_name}_results.csv", index=False)

    # === Save Confusion Matrix ===


    cm = confusion_matrix(y_test, y_pred_test, labels=sorted(y.unique()))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=sorted(y.unique()))
    
    f = open(f"results/cm_{province_name}.txt", "a")
    f.write(f"{cm}")
    f.close()
    disp.plot(cmap='Blues', ax=ax, values_format='d')
    plt.title(f"Confusion Matrix - DT ({province_name})")
    plt.tight_layout()
    plt.savefig(f"results/confusion_matrix_dt_{province_name}.png", dpi=300)
    plt.close()

    print(f"📊 Finished: {province_name} ✅")

# adaboost.py
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier  # for base_estimator
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
import optuna
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

def train_adaboost_for_province(df, province_name):
    print(f"\n⚡ Training AdaBoost for {province_name}")

    X = df.drop(columns=['spi_class'])
    y = df['spi_class']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Drop non-numeric cols
    drop_cols = ['time', 'province', 'location']
    X_train = X_train.drop(columns=[col for col in drop_cols if col in X_train.columns], errors='ignore')
    X_test = X_test.drop(columns=[col for col in drop_cols if col in X_test.columns], errors='ignore')

    # === Optuna tuning ===
    def objective(trial):
        base_est = DecisionTreeClassifier(
            max_depth=trial.suggest_int("max_depth", 2, 10),
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
            class_weight="balanced",
            random_state=42
        )
        model = AdaBoostClassifier(
            estimator=base_est,
            n_estimators=trial.suggest_int("n_estimators", 50, 200),
            learning_rate=trial.suggest_float("learning_rate", 0.1, 2.0),
            random_state=42
        )
        scores = cross_val_score(
            model, X_train, y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="f1_macro", n_jobs=-1
        )
        return np.mean(scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    best_params = study.best_params
    print("✅ Best Params:", best_params)

    # Save best parameters
    pd.DataFrame([best_params]).to_csv(f"results/ab_{province_name}_best_params.csv", index=False)

    # === Rebuild best model ===
    best_base_est = DecisionTreeClassifier(
        max_depth=best_params['max_depth'],
        criterion=best_params['criterion'],
        class_weight="balanced",
        random_state=42
    )
    model = AdaBoostClassifier(
        estimator=best_base_est,
        n_estimators=best_params['n_estimators'],
        learning_rate=best_params['learning_rate'],
        random_state=42
    )

    # === Cross-validation metrics ===
    cv_metrics = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for i, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
        model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        y_pred_val = model.predict(X_train.iloc[val_idx])
        cv_metrics.append({
            "province": province_name,
            "model": "AdaBoost",
            "fold": i,
            "type": "cv",
            "accuracy": accuracy_score(y_train.iloc[val_idx], y_pred_val),
            "f1_macro": f1_score(y_train.iloc[val_idx], y_pred_val, average='macro'),
            "f1_weighted": f1_score(y_train.iloc[val_idx], y_pred_val, average='weighted'),
            "precision_macro": precision_score(y_train.iloc[val_idx], y_pred_val, average='macro'),
            "recall_macro": recall_score(y_train.iloc[val_idx], y_pred_val, average='macro')
        })

    # === Train full model and evaluate on test set ===
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)

    test_metrics = {
        "province": province_name,
        "model": "AdaBoost",
        "fold": "test",
        "type": "test",
        "accuracy": accuracy_score(y_test, y_pred_test),
        "f1_macro": f1_score(y_test, y_pred_test, average='macro'),
        "f1_weighted": f1_score(y_test, y_pred_test, average='weighted'),
        "precision_macro": precision_score(y_test, y_pred_test, average='macro'),
        "recall_macro": recall_score(y_test, y_pred_test, average='macro')
    }

    # Save metrics
    all_results = pd.DataFrame(cv_metrics + [test_metrics])
    all_results.to_csv(f"results/ab_{province_name}_results.csv", index=False)

    # === Save Confusion Matrix ===
    cm = confusion_matrix(y_test, y_pred_test, labels=sorted(y.unique()))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=sorted(y.unique()))
    with open(f"results/cm_ab_{province_name}.txt", "w") as f:
        f.write(f"{cm}")
    disp.plot(cmap='Oranges', ax=ax, values_format='d')
    plt.title(f"Confusion Matrix - AdaBoost ({province_name})")
    plt.tight_layout()
    plt.savefig(f"results/confusion_matrix_ab_{province_name}.png", dpi=300)
    plt.close()

    print(f"📊 Finished: {province_name} ✅")



#main.py
from src.preprocess import load_climate_data, load_province_geometries, filter_by_province, create_col_name, transform_index_df, merge_indices_to_climate
from src.spi import calculate_spi, classify_spi
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from src.feature_engineering import generate_features_for_tree_models
from src.prepare_training_data import prepare_transformer_inputs, build_sequences_by_location
from src.dt import train_decision_tree_for_province
from src.rf import train_random_forest_for_province
from src.transformer_model import train_transformer_for_province
from src.adaboost import train_adaboost_for_province

# Load cleaned climate data
df = load_climate_data('data/monthly_data.nc')

# Load province geometries
province_indices = {
    'Gilan': 3,
    'Golestan': 9,
    'Mazandaran': 15
}
provinces = load_province_geometries('data/ir.shp', province_indices)
# Filter data for each province
gilan_df = filter_by_province(df, provinces['Gilan'])
golestan_df = filter_by_province(df, provinces['Golestan'])
mazandaran_df = filter_by_province(df, provinces['Mazandaran'])

gilan = calculate_spi(gilan_df)
golestan = calculate_spi(golestan_df)
mazandaran = calculate_spi(mazandaran_df)

gilan['spi_class'] = gilan['spi'].apply(classify_spi)
golestan['spi_class'] = golestan['spi'].apply(classify_spi)
mazandaran['spi_class'] = mazandaran['spi'].apply(classify_spi)
# Load index CSVs
nao = pd.read_csv('data/NAO.csv', header=None, skiprows=1)
soi = pd.read_csv('data/SOI.csv', header=None)
oni = pd.read_csv('data/ONI.csv', header=None, skiprows=1)

# Assign column names
nao.columns = create_col_name('nao')
soi.columns = create_col_name('soi')
oni.columns = create_col_name('oni')

# Transform to long format
nao_t = transform_index_df(nao, 'nao')
soi_t = transform_index_df(soi, 'soi')
oni_t = transform_index_df(oni, 'oni')

# Merge with province-level climate data
gilan_final = merge_indices_to_climate(gilan, nao_t, soi_t, oni_t)
golestan_final = merge_indices_to_climate(golestan, nao_t, soi_t, oni_t)
mazandaran_final = merge_indices_to_climate(mazandaran, nao_t, soi_t, oni_t)

# Add full features and label using SPI classifier
gilan_ready = generate_features_for_tree_models(gilan_final, label_func=classify_spi, label_name='spi_class')
golestan_ready = generate_features_for_tree_models(golestan_final, label_func=classify_spi, label_name='spi_class')
mazandaran_ready = generate_features_for_tree_models(mazandaran_final, label_func=classify_spi, label_name='spi_class')
# === Call for each province ===
train_decision_tree_for_province(gilan_ready, "Gilan")
train_decision_tree_for_province(golestan_ready, "Golestan")
train_decision_tree_for_province(mazandaran_ready, "Mazandaran")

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
golestan_final.dropna(inplace=True)

feature_cols = ['u10', 'v10', 'si10', 'd2m', 't2m', 'msl', 'nao', 'soi', 'oni']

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
mazandaran_final.dropna(inplace=True)

feature_cols = ['u10', 'v10', 'si10', 'd2m', 't2m', 'msl', 'nao', 'soi', 'oni']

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

train_adaboost_for_province(gilan_ready, "Gilan")
train_adaboost_for_province(golestan_ready, "Golestan")
train_adaboost_for_province(mazandaran_ready, "Mazandaran")

# === Call for each province ===
train_decision_tree_for_province(gilan_ready, "Gilan")
train_decision_tree_for_province(golestan_ready, "Golestan")
train_decision_tree_for_province(mazandaran_ready, "Mazandaran")

train_random_forest_for_province(gilan_ready, "Gilan")
train_random_forest_for_province(golestan_ready, "Golestan")
train_random_forest_for_province(mazandaran_ready, "Mazandaran")
