import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.model_selection import cross_val_score


def evaluate_fold(model, X_val, y_val):
    y_pred = model.predict(X_val)
    return {
        "accuracy": accuracy_score(y_val, y_pred),
        "f1_macro": f1_score(y_val, y_pred, average='macro'),
        "f1_weighted": f1_score(y_val, y_pred, average='weighted'),
        "precision_macro": precision_score(y_val, y_pred, average='macro'),
        "recall_macro": recall_score(y_val, y_pred, average='macro'),
    }


def cross_validate_best_model(model, X, y, cv=5):
    kf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    results = []

    for train_idx, val_idx in kf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_train, y_train)
        fold_metrics = evaluate_fold(model, X_val, y_val)
        results.append(fold_metrics)

    return pd.DataFrame(results)


def bayes_opt_model(model_type, X_train, y_train, X_test, y_test, n_trials=30, cv=5):
    assert model_type in ['dt', 'rf', 'ab']

    def objective(trial):
        if model_type == 'dt':
            model = DecisionTreeClassifier(
                criterion=trial.suggest_categorical('criterion', ['gini', 'entropy']),
                max_depth=trial.suggest_int('max_depth', 2, 20),
                min_samples_split=trial.suggest_int('min_samples_split', 2, 10),
                min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 5),
                class_weight='balanced',
                random_state=42
            )
        elif model_type == 'rf':
            model = RandomForestClassifier(
                n_estimators=trial.suggest_int('n_estimators', 100, 300, step=50),
                max_depth=trial.suggest_int('max_depth', 10, 50, step=10),
                min_samples_split=trial.suggest_int('min_samples_split', 2, 10),
                min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 5),
                max_features=trial.suggest_categorical('max_features', ['sqrt', 'log2']),
                class_weight='balanced',
                random_state=42
            )
        else:  # AdaBoost
            base_estimator = DecisionTreeClassifier(
                max_depth=trial.suggest_int('max_depth', 2, 10),
                criterion=trial.suggest_categorical('criterion', ['gini', 'entropy']),
                class_weight='balanced',
                random_state=42
            )
            model = AdaBoostClassifier(
                estimator=base_estimator,
                n_estimators=trial.suggest_int('n_estimators', 50, 200),
                learning_rate=trial.suggest_float('learning_rate', 0.1, 2.0),
                random_state=42
            )

        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1_macro', n_jobs=-1)

        
        return scores.mean()

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    best_params = study.best_params

    # Rebuild the best model with the best hyperparameters
    if model_type == 'dt':
        best_model = DecisionTreeClassifier(**best_params, class_weight='balanced', random_state=42)
    elif model_type == 'rf':
        best_model = RandomForestClassifier(**best_params, class_weight='balanced', random_state=42)
    else:
        base_estimator = DecisionTreeClassifier(
            max_depth=best_params['max_depth'],
            criterion=best_params['criterion'],
            class_weight='balanced',
            random_state=42
        )
        best_model = AdaBoostClassifier(
            estimator=base_estimator,
            n_estimators=best_params['n_estimators'],
            learning_rate=best_params['learning_rate'],
            random_state=42
        )

    # Cross-validate again to store fold-wise metrics
    cv_results = cross_validate_best_model(best_model, X_train, y_train, cv=cv)

        # Fit on full training set
    best_model.fit(X_train, y_train)

    # Evaluate on test set
    y_pred = best_model.predict(X_test)
    test_metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average='macro'),
        "f1_weighted": f1_score(y_test, y_pred, average='weighted'),
        "precision_macro": precision_score(y_test, y_pred, average='macro'),
        "recall_macro": recall_score(y_test, y_pred, average='macro'),
    }

    return best_model, best_params, cv_results, test_metrics

