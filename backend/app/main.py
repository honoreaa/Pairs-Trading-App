import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any

# --- App Initialization ---
app = FastAPI(
    title="Pairs Trading API",
    description="API for analyzing pairs trading strategies.",
    version="1.0.0",
)

# --- CORS Middleware ---
# Allows the frontend (running on localhost:3000) to communicate with the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Constants ---
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
DEFAULT_WINDOW = 60 # For rolling calculations
Z_SCORE_THRESHOLD = 2.0

# --- Helper Functions ---

def load_asset_data(ticker: str) -> pd.DataFrame:
    """Loads historical data for a given ticker from a CSV file."""
    file_path = os.path.join(DATA_DIR, f"{ticker.upper()}.csv")
    if not os.path.exists(file_path):
        return None
    try:
        df = pd.read_csv(file_path, index_col='Date', parse_dates=True)
        return df['Adj Close']
    except Exception:
        return None

def calculate_pairs_data(asset1_series: pd.Series, asset2_series: pd.Series, window: int = DEFAULT_WINDOW):
    """
    Calculates all necessary metrics for a pair of assets.
    """
    # 1. Combine and align data
    df = pd.DataFrame({'asset1': asset1_series, 'asset2': asset2_series}).dropna()

    # 2. Calculate Rolling Hedge Ratio using Ordinary Least Squares (OLS)
    rolling_hedge_ratio = []
    for i in range(len(df) - window):
        window_slice = df.iloc[i:i+window]
        y = window_slice['asset1']
        X = sm.add_constant(window_slice['asset2'])
        model = sm.OLS(y, X).fit()
        rolling_hedge_ratio.append(model.params.iloc[1])

    df['hedge_ratio'] = pd.Series(rolling_hedge_ratio, index=df.index[window:])

    # 3. Calculate Spread
    df['spread'] = df['asset1'] - df['hedge_ratio'] * df['asset2']

    # 4. Calculate Rolling Z-Score of the spread
    spread_mean = df['spread'].rolling(window=window).mean()
    spread_std = df['spread'].rolling(window=window).std()
    df['z_score'] = (df['spread'] - spread_mean) / spread_std

    # 5. Calculate Rolling Correlation
    df['rolling_corr'] = df['asset1'].rolling(window=window).corr(df['asset2'])

    # 6. Normalize prices for visualization (starting at 100)
    df['asset1_normalized'] = (df['asset1'] / df['asset1'].iloc[0]) * 100
    df['asset2_normalized'] = (df['asset2'] / df['asset2'].iloc[0]) * 100
    
    # 7. Generate signals based on z-score
    df['signal'] = 0
    df.loc[df['z_score'] > Z_SCORE_THRESHOLD, 'signal'] = -1 # Short the spread
    df.loc[df['z_score'] < -Z_SCORE_THRESHOLD, 'signal'] = 1  # Long the spread

    # Drop NA values created by rolling calculations
    df.dropna(inplace=True)

    return df


# --- API Endpoints ---

@app.get("/", tags=["Root"])
def read_root():
    """Root endpoint for API health check."""
    return {"message": "Welcome to the Pairs Trading API"}

@app.get("/assets", response_model=List[str], tags=["Assets"])
def get_available_assets():
    """
    Lists all available assets by reading the filenames in the data directory.
    """
    try:
        files = os.listdir(DATA_DIR)
        assets = sorted([f.replace('.csv', '') for f in files if f.endswith('.csv')])
        return assets
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Data directory not found. Please run the `get_data.py` script first.")


@app.get("/pair-analysis", response_model=Dict[str, Any], tags=["Analysis"])
def get_pair_analysis(
    asset1: str = Query(..., description="Ticker for the first asset"),
    asset2: str = Query(..., description="Ticker for the second asset"),
    start_date: str = Query(..., description="Start date in YYYY-MM-DD format"),
    end_date: str = Query(..., description="End date in YYYY-MM-DD format"),
):
    """
    Performs pairs analysis for two selected assets over a given time period.
    Returns historical prices, spread, z-score, rolling correlation, and hedge ratio.
    """
    asset1_series = load_asset_data(asset1)
    asset2_series = load_asset_data(asset2)

    if asset1_series is None:
        raise HTTPException(status_code=404, detail=f"Asset data for '{asset1}' not found.")
    if asset2_series is None:
        raise HTTPException(status_code=404, detail=f"Asset data for '{asset2}' not found.")

    # Filter data by date range
    try:
        asset1_filtered = asset1_series.loc[start_date:end_date]
        asset2_filtered = asset2_series.loc[start_date:end_date]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid date range or format. Use YYYY-MM-DD. Error: {e}")

    if asset1_filtered.empty or asset2_filtered.empty:
        raise HTTPException(status_code=404, detail="No data available for the selected date range.")

    # Perform calculations
    analysis_df = calculate_pairs_data(asset1_filtered, asset2_filtered)

    # Format data for JSON response
    analysis_df.index = analysis_df.index.strftime('%Y-%m-%d')
    response_data = analysis_df.reset_index().to_dict(orient='records')

    return {
        "pair": f"{asset1}-{asset2}",
        "z_score_threshold": Z_SCORE_THRESHOLD,
        "data": response_data,
    }
