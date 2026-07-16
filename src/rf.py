import optuna
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import StratifiedKFold, train_test_split


def train_random_forest_for_province(df, province_name):
    print(f"\n🌲 Training Random Forest for {province_name}")

    X = df.drop(columns=["spi_class"])
    y = df["spi_class"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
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
        model = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 300, step=50),
            max_depth=trial.suggest_int("max_depth", 10, 40, step=5),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 4),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="f1_macro",
            n_jobs=-1,
        )
        return np.mean(scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50)
    best_params = study.best_params
    print("✅ Best Params:", best_params)

    # Save params
    pd.DataFrame([best_params]).to_csv(
        f"results/rf_{province_name}_best_params.csv", index=False
    )

    # === Train best model ===
    model = RandomForestClassifier(
        **best_params, class_weight="balanced", random_state=42
    )

    # === Cross-validation metrics ===
    cv_metrics = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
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
    cm = confusion_matrix(y_test, y_pred_test, labels=sorted(y.unique()))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=sorted(y.unique()))

    # Save matrix as text and plot
    with open(f"results/cm_rf_{province_name}.txt", "w") as f:
        f.write(f"{cm}")
    disp.plot(cmap="Greens", ax=ax, values_format="d")
    plt.title(f"Confusion Matrix - RF ({province_name})")
    plt.tight_layout()
    plt.savefig(f"results/confusion_matrix_rf_{province_name}.png", dpi=300)
    plt.close()

    print(f"📊 Finished: {province_name} ✅")
