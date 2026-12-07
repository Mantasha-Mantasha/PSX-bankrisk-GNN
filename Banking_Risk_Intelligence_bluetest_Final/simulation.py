from __future__ import annotations
import numpy as np
import pandas as pd

def run_monte_carlo(returns: pd.DataFrame, forecast: pd.DataFrame, weights: dict[str, float],
                    portfolio_value: float = 1_000_000, horizon: int = 21,
                    simulations: int = 20000, confidence: float = 0.95, seed: int = 42):
    symbols = forecast["Symbol"].tolist()
    weights_arr = np.array([weights.get(s, 0.0) for s in symbols], dtype=float)
    if weights_arr.sum() <= 0:
        raise ValueError("Portfolio weights must sum to a positive number.")
    weights_arr = weights_arr / weights_arr.sum()
    annual_vol = forecast.set_index("Symbol").loc[symbols, "Forecast_Annualized_Volatility"].to_numpy(float)
    daily_vol = annual_vol / np.sqrt(252)
    corr = returns[symbols].corr().reindex(index=symbols, columns=symbols).fillna(0).to_numpy(float)
    # Stabilize the correlation matrix to avoid numerical issues.
    corr = (corr + corr.T) / 2
    eigval, eigvec = np.linalg.eigh(corr)
    corr_psd = eigvec @ np.diag(np.clip(eigval, 1e-6, None)) @ eigvec.T
    d = np.sqrt(np.diag(corr_psd))
    corr_psd = corr_psd / np.outer(d, d)
    cov = np.outer(daily_vol, daily_vol) * corr_psd
    rng = np.random.default_rng(seed)
    daily_asset_returns = rng.multivariate_normal(np.zeros(len(symbols)), cov, size=(simulations, horizon))
    daily_portfolio_returns = daily_asset_returns @ weights_arr
    cumulative = np.prod(1 + daily_portfolio_returns, axis=1) - 1
    pnl = portfolio_value * cumulative
    loss = -pnl
    var = float(np.quantile(loss, confidence))
    cvar = float(loss[loss >= var].mean())
    summary = {
        "Expected_Return": float(np.mean(cumulative)),
        "Median_Return": float(np.median(cumulative)),
        "VaR": var, "CVaR": cvar,
        "Probability_of_Loss": float(np.mean(cumulative < 0)),
        "Worst_5_Percent_Average_Return": float(np.mean(cumulative[cumulative <= np.quantile(cumulative, 0.05)])),
        "Portfolio_Value": float(portfolio_value), "Horizon_Days": int(horizon),
        "Simulations": int(simulations), "Confidence": float(confidence)
    }
    return summary, cumulative, pd.DataFrame({"Simulated_21D_Return": cumulative, "Simulated_PnL": pnl})
