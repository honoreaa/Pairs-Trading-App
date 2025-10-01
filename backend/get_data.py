import yfinance as yf
import os
from datetime import datetime, timedelta

# --- Configuration ---
# List of stock tickers to download
TICKERS = [
    "SPY", "QQQ", "GLD", "SLV", "USO", "UNG",
    "AAPL", "MSFT", "GOOGL", "AMZN",
    "JPM", "BAC", "GS",
    "XLE", "XLF", "XLK",
]
# Time period for historical data
END_DATE = datetime.now()
START_DATE = END_DATE - timedelta(days=10*365) # 10 years of data

# Directory to save the data
DATA_DIR = "data"

def download_data():
    """
    Downloads historical stock data for a list of tickers and saves them as CSV files.
    """
    # Create the data directory if it doesn't exist
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created directory: {DATA_DIR}")

    # Download data for each ticker
    for ticker in TICKERS:
        try:
            print(f"Downloading data for {ticker}...")
            data = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False)

            if data.empty:
                print(f"No data found for {ticker}, skipping.")
                continue

            # Save the data to a CSV file
            file_path = os.path.join(DATA_DIR, f"{ticker}.csv")
            data.to_csv(file_path)
            print(f"Successfully saved data for {ticker} to {file_path}")

        except Exception as e:
            print(f"Could not download data for {ticker}. Error: {e}")

if __name__ == "__main__":
    download_data()
