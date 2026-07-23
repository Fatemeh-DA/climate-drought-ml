"""
Training and evaluation utilities for the Random Forest classifier.
"""

import numpy as np
import optuna
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from training_utils import (
    compute_cv_metrics,
    compute_metrics,
    prepare_train_test_data,
    save_best_params,
    save_confusion_matrix,
    save_results,
)

MODEL_NAME = "RandomForest"
MODEL_ABBR = "RF"  # Used in figure titles
MODEL_FILE_PREFIX = "rf"  # Used in filenames
RANDOM_STATE = 42
CV_FOLDS = 5
OPTUNA_TRIALS = 50


def _objective(
    trial: optuna.Trial,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> float:
    """
    Objective function for Optuna hyperparameter optimization.
    """
    model = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 300, step=50),
        max_depth=trial.suggest_int("max_depth", 10, 40, step=5),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 4),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1_macro",
        n_jobs=-1,
    )

    return np.mean(scores)


def train_random_forest_for_province(
    df: pd.DataFrame,
    province_name: str,
) -> None:
    """
    Train, tune, and evaluate a Random Forest classifier
    for a single province.
    """
    print(f"\n[{MODEL_NAME}] Training {province_name}...")

    X_train, X_test, y_train, y_test = prepare_train_test_data(df)

    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: _objective(trial, X_train, y_train),
        n_trials=OPTUNA_TRIALS,
    )

    best_params = study.best_params

    # Save best hyperparameters
    save_best_params(best_params, province_name, MODEL_FILE_PREFIX)

    # Train the best model
    model = RandomForestClassifier(
        **best_params, class_weight="balanced", random_state=RANDOM_STATE
    )

    # Cross-validation
    cv_metrics = compute_cv_metrics(model, MODEL_NAME, X_train, y_train, province_name)

    # Train the final model
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)

    test_metrics = compute_metrics(
        y_test,
        y_pred_test,
        province_name,
        MODEL_NAME,
        fold="test",
        evaluation_type="test",
    )
    save_results(cv_metrics, test_metrics, MODEL_FILE_PREFIX, province_name)

    # Save confusion matrix
    save_confusion_matrix(
        y_test, y_pred_test, MODEL_ABBR, MODEL_FILE_PREFIX, province_name
    )

    print(f"Finished training {MODEL_NAME} for {province_name}.")
