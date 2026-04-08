import copy

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    LSTM_BATCH_SIZE,
    LSTM_DROPOUT,
    LSTM_EPOCHS,
    LSTM_HIDDEN_SIZE,
    LSTM_LOOKBACK,
    LSTM_PATIENCE,
    RANDOM_SEED,
)


def create_sequences(X, y, lookback=LSTM_LOOKBACK):
    X_seq = []
    y_seq = []
    for i in range(lookback, len(X)):
        X_seq.append(X[i - lookback:i])
        y_seq.append(y[i])
    return np.asarray(X_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.float32)


class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size=LSTM_HIDDEN_SIZE, dropout=LSTM_DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.dropout(x)
        x = self.output(x)
        return x.squeeze(-1)


class LSTMRunner:
    def __init__(
        self,
        lookback=LSTM_LOOKBACK,
        hidden_size=LSTM_HIDDEN_SIZE,
        dropout=LSTM_DROPOUT,
        epochs=LSTM_EPOCHS,
        batch_size=LSTM_BATCH_SIZE,
        patience=LSTM_PATIENCE,
        lr=1e-3,
        seed=RANDOM_SEED,
    ):
        self.lookback = lookback
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.lr = lr
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X_train, y_train, X_val, y_val):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train.to_numpy(), self.lookback)
        X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val.to_numpy(), self.lookback)

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train_seq), torch.tensor(y_train_seq)),
            batch_size=self.batch_size,
            shuffle=False,
        )
        val_loader = DataLoader(
            TensorDataset(torch.tensor(X_val_seq), torch.tensor(y_val_seq)),
            batch_size=self.batch_size,
            shuffle=False,
        )

        model = LSTMRegressor(
            input_size=X_train_seq.shape[2],
            hidden_size=self.hidden_size,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        best_state = None
        best_val_loss = float("inf")
        wait = 0

        for _ in range(self.epochs):
            model.train()
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()

            model.eval()
            losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                    pred = model(xb)
                    losses.append(criterion(pred, yb).item())

            val_loss = float(np.mean(losses)) if losses else float("inf")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        self.model = model
        return self

    def predict(self, X_test):
        X_test_scaled = self.scaler.transform(X_test)
        X_test_seq, _ = create_sequences(X_test_scaled, np.zeros(len(X_test_scaled), dtype=np.float32), self.lookback)
        self.model.eval()
        with torch.no_grad():
            pred = self.model(torch.tensor(X_test_seq).to(self.device)).detach().cpu().numpy()
        return pred
