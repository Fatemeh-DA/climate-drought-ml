import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import optuna


from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

def transformer_cross_val(X_seq, y_seq, model_args, folds=5, device='cuda'):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_seq, y_seq)):
        print(f"\n🔁 Fold {fold + 1}/{folds}")

        X_train, X_val = X_seq[train_idx], X_seq[val_idx]
        y_train, y_val = y_seq[train_idx], y_seq[val_idx]

        model = TransformerClassifier(**model_args).to(device)
        weights = compute_class_weights(y_train)
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                                torch.tensor(y_train, dtype=torch.long)),
                                  batch_size=64, shuffle=True)

        val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                              torch.tensor(y_val, dtype=torch.long)),
                                batch_size=64)

        model = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=15, device=device)

        model.eval()
        with torch.no_grad():
            X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
            preds = model(X_val_tensor).argmax(dim=1).cpu().numpy()
            f1 = f1_score(y_val, preds, average='macro')
            fold_scores.append(f1)

    print("\nFold F1_macro scores:", fold_scores)
    return fold_scores


class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, d_model, num_classes, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.input_proj(x)  # [batch, seq_len, d_model]
        x = self.transformer(x)
        return self.classifier(x[:, -1, :])  # Use last token


def compute_class_weights(y):
    classes = np.unique(y)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y)
    return torch.tensor(weights, dtype=torch.float)


def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=20, device='cpu'):
    model.to(device)
    best_model = None
    best_val_f1 = 0

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

        # Evaluate
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                outputs = model(X_batch)
                preds = torch.argmax(outputs, dim=1).cpu()
                y_true.extend(y_batch.numpy())
                y_pred.extend(preds.numpy())

        f1 = f1_score(y_true, y_pred, average='macro')
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_model = model.state_dict()

        print(f"Epoch {epoch+1}: Val F1_macro = {f1:.4f}")

    model.load_state_dict(best_model)
    return model


def evaluate_model(model, X_test, y_test, device='cpu'):
    model.eval()
    with torch.no_grad():
        X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
        outputs = model(X_test)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

    y_test = y_test.numpy()
    return {
        "accuracy": accuracy_score(y_test, preds),
        "f1_macro": f1_score(y_test, preds, average='macro'),
        "f1_weighted": f1_score(y_test, preds, average='weighted'),
        "precision_macro": precision_score(y_test, preds, average='macro'),
        "recall_macro": recall_score(y_test, preds, average='macro'),
        "report": classification_report(y_test, preds)
    }


def run_transformer_training(X_seq_train, y_seq_train, X_seq_test, y_seq_test, n_trials=30, batch_size=64, device='cuda' if torch.cuda.is_available() else 'cpu'):
    input_dim = X_seq_train.shape[2]
    num_classes = len(np.unique(y_seq_train))

    def objective(trial):
        d_model = trial.suggest_categorical('d_model', [32, 64, 128])
        nhead = trial.suggest_categorical('nhead', [2, 4, 8])
        num_layers = trial.suggest_int('num_layers', 1, 3)
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
        dropout = trial.suggest_float('dropout', 0.1, 0.5)

        model = TransformerClassifier(input_dim, d_model, num_classes, nhead, num_layers, dropout).to(device)
        weights = compute_class_weights(y_seq_train)
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # Data loaders
        dataset = TensorDataset(torch.tensor(X_seq_train, dtype=torch.float32),
                                torch.tensor(y_seq_train, dtype=torch.long))
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        val_loader = DataLoader(dataset, batch_size=batch_size)

        model = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=15, device=device)

        # Evaluate on val set
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                outputs = model(X_batch)
                preds = torch.argmax(outputs, dim=1).cpu()
                y_true.extend(y_batch.numpy())
                y_pred.extend(preds.numpy())

        return f1_score(y_true, y_pred, average='macro')

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)

    # Final model training with best params
    best_params = study.best_params
    print("Best Params:", best_params)

    final_model = TransformerClassifier(input_dim, best_params['d_model'], num_classes,
                                        nhead=best_params['nhead'],
                                        num_layers=best_params['num_layers'],
                                        dropout=best_params['dropout']).to(device)

    weights = compute_class_weights(y_seq_train)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(final_model.parameters(), lr=best_params['lr'])

    # Full training
    full_dataset = TensorDataset(torch.tensor(X_seq_train, dtype=torch.float32),
                                 torch.tensor(y_seq_train, dtype=torch.long))
    train_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=True)
    final_model = train_model(final_model, train_loader, train_loader, criterion, optimizer, epochs=20, device=device)

    # Final evaluation
    test_metrics = evaluate_model(final_model, X_seq_test, torch.tensor(y_seq_test), device=device)
    print("\nFinal Test Metrics:")
    for k, v in test_metrics.items():
        if k != "report":
            print(f"{k}: {v:.4f}")
        else:
            print(v)

    return final_model, best_params, test_metrics
