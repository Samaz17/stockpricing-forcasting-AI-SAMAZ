import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import config

def fetch_stock_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    Fetch stock data from Yahoo Finance.
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    return df

def fetch_data_for_dates(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch stock data for a specific date range.
    """
    stock = yf.Ticker(ticker)
    df = stock.history(start=start, end=end)
    return df

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare features for the model.
    """
    data = df.copy()
    
    data['Returns'] = data['Close'].pct_change()
    data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
    
    for window in [5, 10, 20, 50]:
        data[f'SMA_{window}'] = data['Close'].rolling(window=window).mean()
        data[f'STD_{window}'] = data['Close'].rolling(window=window).std()
    
    data['Volume_SMA'] = data['Volume'].rolling(window=20).mean()
    
    data['High_Low_Ratio'] = data['High'] / data['Low']
    data['Close_Open_Ratio'] = data['Close'] / data['Open']
    
    data = data.dropna()
    
    return data

def create_sequences(data: np.ndarray, seq_length: int = 60):
    """
    Create sequences for LSTM input.
    """
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

def get_cache_path(ticker: str) -> str:
    return os.path.join(config.CACHE_DIR, f"{ticker}_data.csv")

def get_cached_data(ticker: str) -> pd.DataFrame:
    cache_path = get_cache_path(ticker)
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)
    return None

def cache_data(ticker: str, df: pd.DataFrame):
    cache_path = get_cache_path(ticker)
    df.to_csv(cache_path)

def load_stock_data(ticker: str, lookback_days: int = 180, use_cache: bool = True) -> pd.DataFrame:
    """
    Load stock data with caching.
    """
    if use_cache:
        cached = get_cached_data(ticker)
        if cached is not None:
            return cached
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=lookback_days + 100)
    
    df = fetch_data_for_dates(
        ticker,
        start_date.strftime('%Y-%m-%d'),
        end_date.strftime('%Y-%m-%d')
    )
    
    if df.empty:
        raise ValueError(f"No data found for ticker: {ticker}")
    
    df = prepare_features(df)
    
    if use_cache:
        cache_data(ticker, df)
    
    return df
