# Banking Risk Intelligence System

A responsive Streamlit dashboard for PSX banking-sector analysis, PyTorch Graph Convolutional Network (GCN) volatility forecasting, and Monte Carlo portfolio risk simulation.

The app has an in-app **Display mode** selector (Light / Dark). Both modes use one palette defined in `app.py` (`PALETTES`): white, very light green, soft sage and charcoal-green text with an emerald accent in Light mode, and a deep navy background with near-white text and a mint accent in Dark mode. Messages and data tables are drawn by the app itself, and Streamlit's inputs, dropdown menus, buttons, uploader and expanders are styled with narrow, component-specific CSS so that background and text always change together.

## Included companies
ABL, AKBL, BAFL, BAHL, BOP, HBL, MCB, MEBL, NBP and UBL.

Bundled data period: **1 October 2025 to 30 October 2026** (271 observations per company in the supplied combined file).

## Features
- Combined and individual bank OHLCV CSV data
- CSV upload for a combined file or individual company files
- Historical price and volume exploration
- Cross-bank volatility and return-correlation analysis
- A two-layer **PyTorch GCN**: banks are graph nodes; return correlations define weighted edges
- Next-21-trading-session forward realized-volatility target
- Chronological out-of-sample testing and comparison with a trailing-volatility baseline
- Monte Carlo simulation of correlated portfolio returns, with VaR and CVaR
- CSV downloads for forecasts, scenarios, risk summaries and source data
- Light/Dark display selector and responsive layouts (desktop, tablet, phone)
- Theme-aware metric cards, messages, CSV uploader, controls and tables

## Project structure
```
app.py                  Streamlit app (entry point)
data_processing.py      CSV validation, normalisation, feature engineering
gnn_model.py            PyTorch GCN, chronological backtest, forecast
simulation.py           Monte Carlo VaR / CVaR
requirements.txt        Pinned dependency ranges
.streamlit/config.toml  Base theme and server settings
data/                   Combined dataset + data/individual/<BANK>.csv
```

## Run locally
Python 3.10 - 3.12 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```
`torch` is a large download. For a smaller CPU-only install, run
`pip install torch --index-url https://download.pytorch.org/whl/cpu` first, then `pip install -r requirements.txt`.

## Upload to GitHub
1. Extract the ZIP. Open the extracted folder (it contains `app.py` directly, not another nested folder).
2. Create an empty repository on GitHub (no README/licence, since the project already has them).
3. In that folder run:
```bash
git init
git add .
git commit -m "Banking Risk Intelligence System"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
Check on GitHub that `app.py` is at the repository root.

## Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Choose **Create app** and select your repository and branch (`main`).
3. Set **Main file path** to `app.py`.
4. Under **Advanced settings** choose Python 3.11 or 3.12.
5. Click **Deploy**. Streamlit installs `requirements.txt`; the first start (PyTorch install) can take several minutes.

The first visit to the GNN Forecast or Monte Carlo page trains the GCN, which takes a short while.

## CSV upload format
The app accepts a combined CSV or one or more individual bank CSVs. Required columns:

`Date, Symbol, Open, High, Low, Close_Adjusted, Volume`

For individual files, `Symbol` may be omitted if the filename is the ticker (for example `UBL.csv`). Invalid files produce a message naming the file and the problem. Rows removed during validation (missing or unparseable values, non-positive prices, duplicate Symbol+Date rows) are counted and shown after upload, never dropped silently. Common aliases such as `Adjusted_Close`, `Adj_Close`, `Opening`, `Closing`, and `Vol` are normalized.

The source field `Close_Adjusted` is preserved. The app calculates returns and volatility from adjusted close. It does not assume Open/High/Low share the same adjustment basis.

## GCN method
- Nodes: selected banking companies
- Edges: absolute pairwise correlations of daily log returns
- Node features: daily log return, 5-day annualized volatility, 21-day annualized volatility, log-volume change
- Target: annualized realized volatility of the next 21 trading-session returns
- Model: two graph-convolution layers in PyTorch with ReLU and dropout
- Evaluation: chronological holdout, 21-date purge around split boundaries, MAE/RMSE and historical-volatility baseline

## Risk simulation
The Monte Carlo module simulates correlated daily returns for 21 trading sessions. It uses the GCN volatility forecast for each stock and the observed return correlation matrix. Portfolio weights are normalized automatically. VaR and CVaR are reported as currency losses for the entered portfolio value.

## Important limitations
- The dataset is historical and ends on 30 October 2026. Forecasts are as-of that date unless users upload newer data.
- One year is a relatively short training history for a GNN. Performance must be interpreted cautiously. The dashboard compares GCN test errors with a historical-volatility baseline and warns when the GCN does not outperform it.
- The GCN predicts volatility, not future stock prices or guaranteed returns.
- The simulation uses a simplified zero-drift multivariate-normal return model; actual markets may have fat tails, jumps, changing correlations and liquidity effects.
- This is an academic prototype, not investment advice.
