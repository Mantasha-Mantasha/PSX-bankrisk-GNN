from __future__ import annotations
import numpy as np
import pandas as pd

REQUIRED = ["Date", "Symbol", "Open", "High", "Low", "Close_Adjusted", "Volume"]
FEATURES = ["Return", "Volatility_5D", "Volatility_21D", "Log_Volume_Change"]

def normalize_columns(frame: pd.DataFrame, default_symbol: str | None = None,
                      report: dict | None = None) -> pd.DataFrame:
    """Normalize common CSV header variations without changing adjusted-close meaning."""
    df = frame.copy()
    aliases = {
        "date": "Date", "timestamp": "Date",
        "symbol": "Symbol", "company": "Symbol", "company_name": "Symbol", "company symbol": "Symbol",
        "open": "Open", "opening": "Open", "opening_price": "Open",
        "high": "High", "highest": "High", "high_price": "High",
        "low": "Low", "lowest": "Low", "low_price": "Low",
        "close_adjusted": "Close_Adjusted", "adjusted_close": "Close_Adjusted",
        "adj_close": "Close_Adjusted", "close": "Close_Adjusted", "closing": "Close_Adjusted",
        "volume": "Volume", "vol": "Volume"
    }
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower().replace("-", "_").replace(" ", "_")
        rename[col] = aliases.get(key, col)
    df = df.rename(columns=rename)
    # Handle common spelling after spaces were converted to underscores.
    if "Close_Adjusted" not in df and "close_adjusted" in df.columns:
        df = df.rename(columns={"close_adjusted": "Close_Adjusted"})
    if "Symbol" not in df.columns and default_symbol:
        df["Symbol"] = default_symbol.upper()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing)
                         + ". Columns found: " + ", ".join(map(str, frame.columns)))
    df = df[REQUIRED].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in ["Open", "High", "Low", "Close_Adjusted", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    rows_in = len(df)
    df = df.dropna(subset=REQUIRED)
    rows_after_na = len(df)
    df = df[(df["Close_Adjusted"] > 0) & (df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0)]
    rows_after_price = len(df)
    df = df.sort_values(["Symbol", "Date"]).drop_duplicates(["Symbol", "Date"], keep="last")
    if report is not None:  # row accounting so nothing is dropped silently
        report.update({
            "rows_read": rows_in,
            "removed_missing_or_unparseable": rows_in - rows_after_na,
            "removed_non_positive_price": rows_after_na - rows_after_price,
            "removed_duplicate_symbol_date": rows_after_price - len(df),
            "rows_kept": len(df),
        })
    return df.reset_index(drop=True)

def load_uploaded_files(uploaded_files, return_report: bool = False):
    """Read, validate and combine uploaded CSV files.

    Raises ValueError with a file-specific message for unreadable or invalid files.
    With return_report=True also returns a dict that accounts for every row read/removed.
    """
    frames, file_reports = [], []
    for file in uploaded_files:
        try:
            temp = pd.read_csv(file)
        except pd.errors.EmptyDataError:
            raise ValueError(f"'{file.name}' is empty.") from None
        except Exception as exc:  # unreadable / not a CSV
            raise ValueError(f"'{file.name}' could not be read as a CSV file ({exc}).") from None
        # If a single-company file has no Symbol, infer it from its filename.
        symbol = file.name.rsplit(".", 1)[0].upper()
        file_report: dict = {}
        try:
            frame = normalize_columns(temp, default_symbol=symbol, report=file_report)
        except ValueError as exc:
            raise ValueError(f"'{file.name}': {exc}") from None
        if frame.empty:
            raise ValueError(f"'{file.name}' has no valid rows after validation "
                             "(check dates, numeric columns and positive prices).")
        file_report["file"] = file.name
        file_reports.append(file_report)
        frames.append(frame)
    if not frames:
        raise ValueError("Please upload at least one CSV file.")
    combined_in = pd.concat(frames, ignore_index=True)
    cross_report: dict = {}
    combined = normalize_columns(combined_in, report=cross_report)
    if return_report:
        return combined, {"files": file_reports,
                          "cross_file_duplicates_removed": cross_report["removed_duplicate_symbol_date"],
                          "rows_kept": len(combined)}
    return combined

def load_default_data(path: str) -> pd.DataFrame:
    return normalize_columns(pd.read_csv(path))

def build_features(raw: pd.DataFrame, horizon: int = 21) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all feature rows plus a labelled subset with forward realized volatility."""
    df = normalize_columns(raw)
    parts = []
    for symbol, group in df.groupby("Symbol"):
        g = group.sort_values("Date").copy()
        logret = np.log(g["Close_Adjusted"] / g["Close_Adjusted"].shift(1))
        g["Return"] = logret
        g["Volatility_5D"] = logret.rolling(5, min_periods=5).std() * np.sqrt(252)
        g["Volatility_21D"] = logret.rolling(21, min_periods=21).std() * np.sqrt(252)
        g["Log_Volume_Change"] = np.log1p(g["Volume"].clip(lower=0)).diff()
        # Future returns t+1 ... t+horizon: target is not an input feature.
        future = logret.shift(-1)
        g["Target_Forward_Volatility_21D"] = (
            future.iloc[::-1].rolling(horizon, min_periods=horizon).std().iloc[::-1] * np.sqrt(252)
        )
        parts.append(g)
    all_features = pd.concat(parts, ignore_index=True)
    labelled = all_features.dropna(subset=FEATURES + ["Target_Forward_Volatility_21D"]).copy()
    return all_features, labelled

def validate_dataset(df: pd.DataFrame) -> dict:
    symbols = sorted(df["Symbol"].unique().tolist())
    dates_per_symbol = df.groupby("Symbol")["Date"].nunique()
    return {
        "rows": int(len(df)),
        "companies": len(symbols),
        "symbols": symbols,
        "start": df["Date"].min(),
        "end": df["Date"].max(),
        "missing": int(df[REQUIRED].isna().sum().sum()),
        "duplicates": int(df.duplicated(["Symbol", "Date"]).sum()),
        "min_observations": int(dates_per_symbol.min()) if len(dates_per_symbol) else 0,
        "max_observations": int(dates_per_symbol.max()) if len(dates_per_symbol) else 0,
    }
