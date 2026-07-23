"""
Training and evaluation utilities for the Transformer classifier.
"""

import numpy as np
import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

from training_utils import (
    compute_metrics,
    save_best_params,
    save_confusion_matrix,
    save_results,
)

BATCH_SIZE = 64
EPOCHS = 15
CV_FOLDS = 5
RANDOM_STATE = 42
OPTUNA_TRIALS = 30
MODEL_NAME = "Transformer"
MODEL_ABBR = "Transformer"
MODEL_FILE_PREFIX = "transformer"


class TransformerClassifier(nn.Module):
    """
    Transformer-based classifier for sequence classification tasks.
    """
    def __init__(
        self, input_dim, d_model, num_classes, nhead=4, num_layers=2, dropout=0.1
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.transformer(x)

        return self.classifier(x[:, -1, :])  # Use the last token.


def compute_class_weights(
    y: np.ndarray,
) -> torch.Tensor:
    """
    Compute balanced class weights for the training labels.

    Parameters
    ----------
    y : np.ndarray
        Training labels.

    Returns
    -------
    torch.Tensor
        Class weights for use with CrossEntropyLoss.
    """
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)

    return torch.tensor(weights, dtype=torch.float)


def train_transformer_model(
    model: TransformerClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
    epochs: int = 20,
) -> TransformerClassifier:
    """
    Train a Transformer model and keep the parameters from the
    epoch with the highest validation macro F1-score.
    """
    best_f1 = float("-inf")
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

        f1 = f1_score(y_true, y_pred, average="macro")

        if f1 > best_f1:
            best_f1 = f1
            best_model_state = model.state_dict()

    model.load_state_dict(best_model_state)

    return model


def evaluate_fold(
    model: TransformerClassifier,
    X_seq: np.ndarray,
    y_seq: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> tuple[list[int], list[int]]:
    """
    Train and evaluate a Transformer model on one
    cross-validation fold.
    """
    train_ds = TensorDataset(
        torch.tensor(X_seq[train_idx], dtype=torch.float32),
        torch.tensor(y_seq[train_idx], dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(X_seq[val_idx], dtype=torch.float32),
        torch.tensor(y_seq[val_idx], dtype=torch.long),
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = train_transformer_model(
        model, train_loader, val_loader, criterion, optimizer, device, epochs=EPOCHS
    )

    y_true, y_pred = [], []
    with torch.no_grad():
        for Xb, yb in val_loader:
            Xb = Xb.to(device)
            preds = model(Xb).argmax(dim=1).cpu().numpy()
            y_true.extend(yb.numpy())
            y_pred.extend(preds)

    return y_true, y_pred


def create_training_components(
    model: TransformerClassifier,
    y: np.ndarray,
    lr: float,
    device: str,
) -> tuple[nn.Module, torch.optim.Optimizer]:
    """
    Create the loss function and optimizer for Transformer training.
    """
    weights = compute_class_weights(y)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    return criterion, optimizer


# Optuna tuning
def _objective(
    trial: optuna.Trial,
    input_dim: int,
    num_classes: int,
    X_seq: np.ndarray,
    y_seq: np.ndarray,
    device: str,
) -> float:
    """
    Objective function for Optuna hyperparameter optimization.
    """
    
    d_model = trial.suggest_categorical("d_model", [32, 64, 128])
    nhead = trial.suggest_categorical("nhead", [2, 4, 8])
    num_layers = trial.suggest_int("num_layers", 1, 3)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

    model = TransformerClassifier(
        input_dim, d_model, num_classes, nhead, num_layers, dropout
    ).to(device)
    criterion, optimizer = create_training_components(
        model,
        y_seq,
        lr,
        device,
    )

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    macro_scores = []

    for train_idx, val_idx in skf.split(X_seq, y_seq):

        y_true, y_pred = evaluate_fold(
            model, X_seq, y_seq, train_idx, val_idx, criterion, optimizer, device
        )

        macro_scores.append(f1_score(y_true, y_pred, average="macro"))

    return np.mean(macro_scores)


def build_transformer(
    input_dim: int,
    num_classes: int,
    params: dict[str, object],
    device: str,
) -> TransformerClassifier:
    """
    Create a Transformer classifier from a set of hyperparameters.
    """

    return TransformerClassifier(
        input_dim,
        params["d_model"],
        num_classes,
        nhead=params["nhead"],
        num_layers=params["num_layers"],
        dropout=params["dropout"],
    ).to(device)


def train_transformer_for_province(
    province_name: str,
    X_seq: np.ndarray,
    y_seq: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_trials: int = OPTUNA_TRIALS,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:
    """
    Train, tune, and evaluate a Transformer classifier
    for a single province.
    """

    print(f"\n[{MODEL_NAME}] Training {province_name}...")

    input_dim = X_seq.shape[2]
    num_classes = len(np.unique(y_seq))

    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: _objective(
            trial,
            input_dim,
            num_classes,
            X_seq,
            y_seq,
            device,
        ),
        n_trials=n_trials,
    )

    best_params = study.best_params

    save_best_params(best_params, province_name, MODEL_FILE_PREFIX)

    # CV with best hyperparameters (save per-fold metrics)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_fold_metrics = []

    for fold_id, (train_idx, val_idx) in enumerate(skf.split(X_seq, y_seq), start=1):
        model = build_transformer(input_dim, num_classes, best_params, device)

        criterion, optimizer = create_training_components(
            model,
            y_seq[train_idx],
            best_params["lr"],
            device,
        )

        y_true, y_pred = evaluate_fold(
            model, X_seq, y_seq, train_idx, val_idx, criterion, optimizer, device
        )

        fold_metrics = compute_metrics(
            y_true,
            y_pred,
            province_name,
            MODEL_NAME,
            fold=fold_id,
            evaluation_type="cv",
        )
        cv_fold_metrics.append(fold_metrics)

    # Train final model
    final_model = build_transformer(input_dim, num_classes, best_params, device)

    criterion, optimizer = create_training_components(
        final_model,
        y_seq,
        best_params["lr"],
        device,
    )

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_seq, dtype=torch.float32),
            torch.tensor(y_seq, dtype=torch.long),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.long),
        ),
        batch_size=BATCH_SIZE,
    )

    final_model = train_transformer_model(
        final_model, train_loader, test_loader, criterion, optimizer, device
    )

    # Test Evaluation
    y_true, y_pred = [], []

    with torch.no_grad():
        for Xb, yb in test_loader:
            Xb = Xb.to(device)
            preds = final_model(Xb).argmax(dim=1).cpu().numpy()
            y_true.extend(yb.numpy())
            y_pred.extend(preds)

    test_metrics = compute_metrics(
        y_true,
        y_pred,
        province_name,
        MODEL_NAME,
        fold="test",
        evaluation_type="test",
    )

    save_results(cv_fold_metrics, test_metrics, MODEL_FILE_PREFIX, province_name)

    # Save confusion matrix
    save_confusion_matrix(y_true, y_pred, MODEL_ABBR, MODEL_FILE_PREFIX, province_name)

    print(f"Finished training {MODEL_NAME} for {province_name}.")
