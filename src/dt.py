"""
Training and evaluation utilities for the Decision Tree classifier.
"""
from pathlib import Path

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

import optuna
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
OPTUNA_TRIALS = 50
FIGURE_DPI = 300


# === Function to run DT for one province ===
def train_decision_tree_for_province(df: pd.DataFrame, province_name: str) -> None:
    print(f"\n🌱 Training Decision Tree for {province_name}")

    X = df.drop(columns=["spi_class"])
    y = df["spi_class"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # Drop non-numeric cols like 'time' if still there
    drop_cols = ["time", "province", "location"]
    X_train = X_train.drop(
        columns=[col for col in drop_cols if col in X_train.columns], errors="ignore"
    )
    X_test = X_test.drop(
        columns=[col for col in drop_cols if col in X_test.columns], errors="ignore"
    )

    # === Optuna tuning ===
    def objective(trial):
        model = DecisionTreeClassifier(
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
            max_depth=trial.suggest_int("max_depth", 3, 30),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=StratifiedKFold(
                n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
            ),
            scoring="f1_macro",
            n_jobs=-1,
        )

        return np.mean(scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=OPTUNA_TRIALS)
    best_params = study.best_params
    print("✅ Best Params:", best_params)

    # Save params
    pd.DataFrame([best_params]).to_csv(
        RESULTS_DIR / f"dt_{province_name}_best_params.csv"
    )

    # === Train best model ===
    model = DecisionTreeClassifier(
        **best_params, class_weight="balanced", random_state=RANDOM_STATE
    )

    # === Cross-validation metrics ===
    cv_metrics = []
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for i, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
        model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        y_pred_val = model.predict(X_train.iloc[val_idx])
        cv_metrics.append(
            {
                "province": province_name,
                "model": "DecisionTree",
                "fold": i,
                "type": "cv",
                "accuracy": accuracy_score(y_train.iloc[val_idx], y_pred_val),
                "f1_macro": f1_score(
                    y_train.iloc[val_idx], y_pred_val, average="macro"
                ),
                "f1_weighted": f1_score(
                    y_train.iloc[val_idx], y_pred_val, average="weighted"
                ),
                "precision_macro": precision_score(
                    y_train.iloc[val_idx], y_pred_val, average="macro"
                ),
                "recall_macro": recall_score(
                    y_train.iloc[val_idx], y_pred_val, average="macro"
                ),
            }
        )

    # === Train full model and evaluate on test set ===
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)

    test_metrics = {
        "province": province_name,
        "model": "DecisionTree",
        "fold": "test",
        "type": "test",
        "accuracy": accuracy_score(y_test, y_pred_test),
        "f1_macro": f1_score(y_test, y_pred_test, average="macro"),
        "f1_weighted": f1_score(y_test, y_pred_test, average="weighted"),
        "precision_macro": precision_score(y_test, y_pred_test, average="macro"),
        "recall_macro": recall_score(y_test, y_pred_test, average="macro"),
    }

    # Save metrics
    all_results = pd.DataFrame(cv_metrics + [test_metrics])
    all_results.to_csv(RESULTS_DIR / f"dt_{province_name}_results.csv")

    # === Save Confusion Matrix ===

    cm = confusion_matrix(y_test, y_pred_test, labels=sorted(y.unique()))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=sorted(y.unique()))


    with open( RESULTS_DIR / f"cm_{province_name}.txt","w") as f:
        f.write(str(cm))

    disp.plot(cmap="Blues", ax=ax, values_format="d")
    plt.title(f"Confusion Matrix - DT ({province_name})")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"results/confusion_matrix_dt_{province_name}.png", dpi=FIGURE_DPI)
    plt.close()

    print(f"📊 Finished: {province_name} ✅")
