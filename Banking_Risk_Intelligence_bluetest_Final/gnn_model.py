from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from data_processing import FEATURES

class GraphConvolution(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))
    def forward(self, x, adjacency):
        return adjacency @ self.linear(x) + self.bias

class PSXGCN(nn.Module):
    """Two-layer graph convolutional network; one output volatility estimate per bank."""
    def __init__(self, n_features: int, hidden: int = 24, dropout: float = 0.15):
        super().__init__()
        self.gc1 = GraphConvolution(n_features, hidden)
        self.gc2 = GraphConvolution(hidden, 1)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, adjacency):
        x = torch.relu(self.gc1(x, adjacency))
        x = self.dropout(x)
        return self.gc2(x, adjacency).squeeze(-1)

def normalized_adjacency(correlation: pd.DataFrame, symbols: list[str], threshold: float = 0.15) -> np.ndarray:
    corr = correlation.reindex(index=symbols, columns=symbols).fillna(0).to_numpy(dtype=np.float32)
    weights = np.abs(corr)
    weights[weights < threshold] = 0.0
    np.fill_diagonal(weights, 1.0)
    degree = weights.sum(axis=1)
    inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(degree, 1e-8)))
    return (inv_sqrt @ weights @ inv_sqrt).astype(np.float32)

def _date_tensor(frame: pd.DataFrame, symbols: list[str], feature_scaler, target_scaler):
    xs, ys, dates = [], [], []
    for date, day in frame.groupby("Date"):
        day = day.set_index("Symbol").reindex(symbols)
        if day[FEATURES].isna().any().any() or day["Target_Forward_Volatility_21D"].isna().any():
            continue
        xs.append(feature_scaler.transform(day[FEATURES]))
        ys.append(target_scaler.transform(day[["Target_Forward_Volatility_21D"]]).ravel())
        dates.append(pd.Timestamp(date))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), dates

def train_gcn(labelled: pd.DataFrame, all_features: pd.DataFrame, epochs: int = 160, learning_rate: float = 0.008):
    """Chronological, purged backtest followed by a final full-labelled-data fit."""
    torch.manual_seed(42)
    np.random.seed(42)
    symbols = sorted(labelled["Symbol"].unique().tolist())
    dates = sorted(pd.to_datetime(labelled["Date"].unique()))
    if len(symbols) < 2 or len(dates) < 100:
        raise ValueError("The GCN needs at least two companies and approximately 100 labelled trading dates.")
    # Reserve a 20% test block and 15% validation block. Purge 21 dates at boundaries
    # because the forward target windows overlap across adjacent dates.
    n = len(dates)
    test_start = int(n * 0.80)
    val_start = int(n * 0.65)
    purge = 21
    train_dates = dates[:max(1, val_start - purge)]
    val_dates = dates[min(val_start, max(1, val_start)):max(val_start, test_start - purge)]
    test_dates = dates[test_start:]
    if len(train_dates) < 50 or len(test_dates) < 10:
        raise ValueError("Not enough dates after chronological split and 21-day purging.")

    train_rows = labelled[labelled["Date"].isin(train_dates)]
    feature_scaler = StandardScaler().fit(train_rows[FEATURES])
    target_scaler = StandardScaler().fit(train_rows[["Target_Forward_Volatility_21D"]])

    # Estimate graph only from the training period to avoid look-ahead in the backtest.
    train_returns = all_features[all_features["Date"].isin(train_dates)].pivot(
        index="Date", columns="Symbol", values="Return"
    ).reindex(columns=symbols)
    corr_train = train_returns.corr().fillna(0)
    adjacency_np = normalized_adjacency(corr_train, symbols)
    adjacency = torch.tensor(adjacency_np, dtype=torch.float32)

    X, Y, sample_dates = _date_tensor(labelled, symbols, feature_scaler, target_scaler)
    train_mask = np.array([d in set(train_dates) for d in sample_dates])
    val_mask = np.array([d in set(val_dates) for d in sample_dates])
    test_mask = np.array([d in set(test_dates) for d in sample_dates])
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise ValueError("Could not create training/test graph samples from the available dates.")

    x_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(Y, dtype=torch.float32)
    model = PSXGCN(len(FEATURES))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_state, best_val, best_epoch, patience = None, float("inf"), 0, 25
    stale = 0
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        prediction = model(x_tensor[train_mask], adjacency)
        loss = loss_fn(prediction, y_tensor[train_mask])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            if val_mask.sum():
                val_loss = loss_fn(model(x_tensor[val_mask], adjacency), y_tensor[val_mask]).item()
            else:
                val_loss = loss.item()
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_scaled = model(x_tensor[test_mask], adjacency).numpy().reshape(-1, 1)
    y_true_scaled = y_tensor[test_mask].numpy().reshape(-1, 1)
    y_pred = target_scaler.inverse_transform(pred_scaled).ravel()
    y_true = target_scaler.inverse_transform(y_true_scaled).ravel()
    # Baseline: current trailing 21-session historical volatility.
    baseline_values = []
    for test_date in np.array(sample_dates)[test_mask]:
        day = labelled[labelled["Date"] == test_date].set_index("Symbol").reindex(symbols)
        baseline_values.extend(day["Volatility_21D"].to_numpy(dtype=float))
    baseline = np.asarray(baseline_values, dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    baseline_mae = float(np.mean(np.abs(y_true - baseline)))
    baseline_rmse = float(np.sqrt(np.mean((y_true - baseline) ** 2)))
    eval_frame = pd.DataFrame({
        "Actual_Forward_Volatility": y_true,
        "GCN_Predicted_Volatility": y_pred,
        "Historical_Volatility_Baseline": baseline,
    })
    # Refit scalers and GCN on all labelled samples for the latest-date forecast.
    final_feature_scaler = StandardScaler().fit(labelled[FEATURES])
    final_target_scaler = StandardScaler().fit(labelled[["Target_Forward_Volatility_21D"]])
    final_corr = all_features.pivot(index="Date", columns="Symbol", values="Return").reindex(columns=symbols).corr().fillna(0)
    final_adj_np = normalized_adjacency(final_corr, symbols)
    final_adj = torch.tensor(final_adj_np, dtype=torch.float32)
    final_model = PSXGCN(len(FEATURES))
    all_X, all_Y, _ = _date_tensor(labelled, symbols, final_feature_scaler, final_target_scaler)
    all_x_t = torch.tensor(all_X, dtype=torch.float32)
    all_y_t = torch.tensor(all_Y, dtype=torch.float32)
    final_optimizer = torch.optim.Adam(final_model.parameters(), lr=learning_rate, weight_decay=1e-4)
    final_epochs = max(30, best_epoch)
    for _ in range(final_epochs):
        final_model.train()
        final_optimizer.zero_grad()
        loss = loss_fn(final_model(all_x_t, final_adj), all_y_t)
        loss.backward()
        final_optimizer.step()
    return {
        "symbols": symbols, "model": final_model, "feature_scaler": final_feature_scaler,
        "target_scaler": final_target_scaler, "adjacency": final_adj_np,
        "metrics": {"MAE": mae, "RMSE": rmse, "Baseline_MAE": baseline_mae,
                    "Baseline_RMSE": baseline_rmse, "Best_Epoch": best_epoch,
                    "Train_Samples": int(train_mask.sum()), "Test_Samples": int(test_mask.sum())},
        "evaluation": eval_frame, "test_dates": np.array(sample_dates)[test_mask],
    }

def forecast_latest(result: dict, all_features: pd.DataFrame) -> pd.DataFrame:
    symbols = result["symbols"]
    latest_date = all_features["Date"].max()
    latest = all_features[all_features["Date"] == latest_date].set_index("Symbol").reindex(symbols)
    if latest[FEATURES].isna().any().any():
        raise ValueError("Latest date does not have complete features for every bank. Check uploaded data.")
    x = result["feature_scaler"].transform(latest[FEATURES])
    model = result["model"]
    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.tensor(x, dtype=torch.float32),
                            torch.tensor(result["adjacency"], dtype=torch.float32)).numpy().reshape(-1, 1)
    forecast = result["target_scaler"].inverse_transform(pred_scaled).ravel()
    # Volatility cannot be negative.
    forecast = np.clip(forecast, 0.0001, None)
    return pd.DataFrame({
        "Symbol": symbols,
        "Forecast_Annualized_Volatility": forecast,
        "Latest_Historical_Volatility_21D": latest["Volatility_21D"].to_numpy(),
        "Forecast_As_Of": latest_date,
    })
