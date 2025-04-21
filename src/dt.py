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
