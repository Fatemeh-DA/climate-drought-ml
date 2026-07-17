from pathlib import Path

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from training_utils import prepare_train_test_data, save_confusion_matrix

RANDOM_STATE = 42
CV_FOLDS = 5
OPTUNA_TRIALS = 50

def train_random_forest_for_province(df, province_name):
    print(f"\n🌲 Training Random Forest for {province_name}")

    X_train, X_test, y_train, y_test = prepare_train_test_data(df)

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

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=OPTUNA_TRIALS)
    best_params = study.best_params
    print("✅ Best Params:", best_params)

    # Save params
    pd.DataFrame([best_params]).to_csv(
        f"results/rf_{province_name}_best_params.csv", index=False
    )

    # === Train best model ===
    model = RandomForestClassifier(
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
                "model": "RandomForest",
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
        "model": "RandomForest",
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
    all_results.to_csv(f"results/rf_{province_name}_results.csv", index=False)

    # === Save Confusion Matrix ===
    labels = sorted(pd.concat([y_train, y_test]).unique())
    title = f"Confusion Matrix - RF ({province_name})"
    filename = RESULTS_DIR / f"confusion_matrix_rf_{province_name}.png"
    cm = confusion_matrix(y_test, y_pred_test, labels=labels)
    save_confusion_matrix(cm, labels, title, filename)

    print(f"📊 Finished: {province_name} ✅")
