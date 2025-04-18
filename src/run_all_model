import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from Tree_Based_Model import bayes_opt_model
from transformer_model import run_transformer_training, transformer_cross_val, TransformerClassifier

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def save_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues', xticks_rotation=45)
    plt.title(title)
    plt.savefig(os.path.join(RESULTS_DIR, filename))
    plt.close()


def collect_test_metrics(name, model_name, metrics):
    return {
        'province': name,
        'model': model_name,
        'type': 'test',
        **{k: metrics[k] for k in ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro', 'recall_macro']}
    }


def collect_cv_metrics(name, model_name, scores):
    return [
        {
            'province': name,
            'model': model_name,
            'type': f'cv_fold_{i+1}',
            'accuracy': None,  # we don't collect per-fold accuracy here
            'f1_macro': score,
            'f1_weighted': None,
            'precision_macro': None,
            'recall_macro': None
        }
        for i, score in enumerate(scores)
    ]


def run_all_models(province_data: dict, feature_cols: list):
    all_results = []

    for name, df in province_data.items():
        print(f"\n🔻 Running for province: {name}")

        # Split features and labels
        from prepare_training_data import prepare_tree_model_data, prepare_transformer_data
        X_train, X_test, y_train, y_test = prepare_tree_model_data(df)

        # --- Tree Models ---
        for model_type in ['dt', 'rf', 'ab']:
            model, params, cv_scores, test_metrics = bayes_opt_model(model_type, X_train, y_train, X_test, y_test)

            all_results.append(collect_test_metrics(name, model_type.upper(), test_metrics))
            all_results.extend(collect_cv_metrics(name, model_type.upper(), cv_scores['f1_macro'].values))

            # Confusion matrix
            from sklearn.metrics import classification_report
            y_pred = model.predict(X_test)
            save_confusion_matrix(y_test, y_pred, f"{model_type.upper()} - {name}", f"cm_{name}_{model_type}.png")

        # --- Transformer ---
        X_seq_train, X_seq_test, y_seq_train, y_seq_test = prepare_transformer_data(
            df, feature_cols=feature_cols)

        model_args = dict(input_dim=X_seq_train.shape[2], d_model=64, num_classes=7)
        transformer_scores = transformer_cross_val(np.array(X_seq_train), np.array(y_seq_train), model_args)

        model, best_params, test_metrics = run_transformer_training(
            X_seq_train, y_seq_train, X_seq_test, y_seq_test)

        all_results.append(collect_test_metrics(name, "Transformer", test_metrics))
        all_results.extend(collect_cv_metrics(name, "Transformer", transformer_scores))

        # Save confusion matrix
        y_pred_test = model(torch.tensor(X_seq_test, dtype=torch.float32)).argmax(dim=1).cpu().numpy()
        save_confusion_matrix(y_seq_test, y_pred_test, f"Transformer - {name}", f"cm_{name}_transformer.png")

    # Save all metrics to one CSV
    df_results = pd.DataFrame(all_results)
    df_results.to_csv(os.path.join(RESULTS_DIR, "all_model_results.csv"), index=False)
    print("\n✅ All results saved to results/all_model_results.csv")
