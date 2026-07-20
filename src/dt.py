"""
Training and evaluation utilities for the Decision Tree classifier.
"""

from pathlib import Path

import optuna
import pandas as pd
import numpy as np

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix


from training_utils import (
    prepare_train_test_data,
    save_confusion_matrix,
    compute_test_metrics,
    save_results,
    compute_cv_metrics,
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
MODEL_NAME = "DecisionTree"
RANDOM_STATE = 42
CV_FOLDS = 5
OPTUNA_TRIALS = 50


# === Optuna tuning ===
def _objective(
    trial: optuna.Trial,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> float:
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
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1_macro",
        n_jobs=-1,
    )

    return np.mean(scores)


# === Function to run DT for one province ===
def train_decision_tree_for_province(df: pd.DataFrame, province_name: str) -> None:
    print(f"\n🌱 Training Decision Tree for {province_name}")

    X_train, X_test, y_train, y_test = prepare_train_test_data(df)

    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: _objective(trial, X_train, y_train),
        n_trials=OPTUNA_TRIALS,
    )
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
    cv_metrics = compute_cv_metrics(model, MODEL_NAME, X_train, y_train, province_name)

    # === Train full model and evaluate on test set ===
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)

    test_metrics = compute_test_metrics(y_test, y_pred_test, province_name, MODEL_NAME)
    save_results(
        cv_metrics, test_metrics, RESULTS_DIR / f"dt_{province_name}_results.csv"
    )

    # === Save Confusion Matrix ===
    labels = sorted(pd.concat([y_train, y_test]).unique())
    title = f"Confusion Matrix - DT ({province_name})"
    filename = RESULTS_DIR / f"confusion_matrix_dt_{province_name}.png"
    cm = confusion_matrix(y_test, y_pred_test, labels=labels)
    save_confusion_matrix(cm, labels, title, filename)

    print(f"📊 Finished: {province_name} ✅")
