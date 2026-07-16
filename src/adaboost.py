from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier  # for base_estimator
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
import optuna
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import matplotlib.pyplot as plt


def train_adaboost_for_province(df, province_name):
    print(f"\n⚡ Training AdaBoost for {province_name}")

    X = df.drop(columns=["spi_class"])
    y = df["spi_class"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Drop non-numeric cols
    drop_cols = ["time", "province", "location"]
    X_train = X_train.drop(
        columns=[col for col in drop_cols if col in X_train.columns], errors="ignore"
    )
    X_test = X_test.drop(
        columns=[col for col in drop_cols if col in X_test.columns], errors="ignore"
    )

    # === Optuna tuning ===
    def objective(trial):
        base_est = DecisionTreeClassifier(
            max_depth=trial.suggest_int("max_depth", 2, 10),
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
            class_weight="balanced",
            random_state=42,
        )
        model = AdaBoostClassifier(
            estimator=base_est,
            n_estimators=trial.suggest_int("n_estimators", 50, 200),
            learning_rate=trial.suggest_float("learning_rate", 0.1, 2.0),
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
    study.optimize(objective, n_trials=20)
    best_params = study.best_params
    print("✅ Best Params:", best_params)

    # Save best parameters
    pd.DataFrame([best_params]).to_csv(
        f"results/ab_{province_name}_best_params.csv", index=False
    )

    # === Rebuild best model ===
    best_base_est = DecisionTreeClassifier(
        max_depth=best_params["max_depth"],
        criterion=best_params["criterion"],
        class_weight="balanced",
        random_state=42,
    )
    model = AdaBoostClassifier(
        estimator=best_base_est,
        n_estimators=best_params["n_estimators"],
        learning_rate=best_params["learning_rate"],
        random_state=42,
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
                "model": "AdaBoost",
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
        "model": "AdaBoost",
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
    all_results.to_csv(f"results/ab_{province_name}_results.csv", index=False)

    # === Save Confusion Matrix ===
    cm = confusion_matrix(y_test, y_pred_test, labels=sorted(y.unique()))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=sorted(y.unique()))
    with open(f"results/cm_ab_{province_name}.txt", "w") as f:
        f.write(f"{cm}")
    disp.plot(cmap="Oranges", ax=ax, values_format="d")
    plt.title(f"Confusion Matrix - AdaBoost ({province_name})")
    plt.tight_layout()
    plt.savefig(f"results/confusion_matrix_ab_{province_name}.png", dpi=300)
    plt.close()

    print(f"📊 Finished: {province_name} ✅")
