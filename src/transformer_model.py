import numpy as np
import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

from training_utils import (
    compute_test_metrics,
    prepare_train_test_data,
    save_best_params,
    compute_cv_metrics,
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

        return self.classifier(x[:, -1, :])  # use last token


def compute_class_weights(
    y: np.ndarray,
) -> torch.Tensor:
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)

    return torch.tensor(weights, dtype=torch.float)


def train_transformer_model(
    model: TransformerClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
    epochs: int = 20,
) -> TransformerClassifier:
    best_f1 = 0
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


def train_transformer_for_province(
    province_name: str,
    X_seq: np.ndarray,
    y_seq: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_trials: int = OPTUNA_TRIALS,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:

    print(f"\n[{MODEL_NAME}] Training {province_name}...")

    input_dim = X_seq.shape[2]
    num_classes = len(np.unique(y_seq))

    # Optuna tuning
    def objective(trial):
        d_model = trial.suggest_categorical("d_model", [32, 64, 128])
        nhead = trial.suggest_categorical("nhead", [2, 4, 8])
        num_layers = trial.suggest_int("num_layers", 1, 3)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

        model = TransformerClassifier(
            input_dim, d_model, num_classes, nhead, num_layers, dropout
        ).to(device)
        weights = compute_class_weights(y_seq)
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        skf = StratifiedKFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
        )
        macro_scores = []

        for train_idx, val_idx in skf.split(X_seq, y_seq):

            y_true, y_pred = evaluate_fold(
                model, X_seq, y_seq, train_idx, val_idx, criterion, optimizer, device
            )

            macro_scores.append(f1_score(y_true, y_pred, average="macro"))

        return np.mean(macro_scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    best_params = study.best_params

    save_best_params(best_params, province_name, MODEL_FILE_PREFIX)

    # CV with best hyperparameters (save per-fold metrics)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_fold_metrics = []

    for fold_id, (train_idx, val_idx) in enumerate(skf.split(X_seq, y_seq), start=1):
        model = TransformerClassifier(
            input_dim,
            best_params["d_model"],
            num_classes,
            nhead=best_params["nhead"],
            num_layers=best_params["num_layers"],
            dropout=best_params["dropout"],
        ).to(device)

        weights = compute_class_weights(y_seq[train_idx])
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        optimizer = torch.optim.Adam(model.parameters(), lr=best_params["lr"])

        y_true, y_pred = evaluate_fold(
            X_seq, y_seq, train_idx, val_idx, criterion, optimizer, device
        )

        fold_metrics = {
            "province": province_name,
            "model": MODEL_NAME,
            "fold": fold_id,
            "type": "cv",
            "accuracy": accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average="macro"),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
            "precision_macro": precision_score(y_true, y_pred, average="macro"),
            "recall_macro": recall_score(y_true, y_pred, average="macro"),
        }
        cv_fold_metrics.append(fold_metrics)

    # Train final model
    final_model = TransformerClassifier(
        input_dim,
        best_params["d_model"],
        num_classes,
        nhead=best_params["nhead"],
        num_layers=best_params["num_layers"],
        dropout=best_params["dropout"],
    ).to(device)

    weights = compute_class_weights(y_seq)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(final_model.parameters(), lr=best_params["lr"])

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

    test_metrics = compute_test_metrics(y_test, y_pred, province_name, MODEL_NAME)

    save_results(cv_fold_metrics, test_metrics, MODEL_FILE_PREFIX, province_name)

    # Save confusion matrix

    save_confusion_matrix(y_test, y_pred, MODEL_ABBR, MODEL_FILE_PREFIX, province_name)

    print(f"Finished training {MODEL_NAME} for {province_name}.")
