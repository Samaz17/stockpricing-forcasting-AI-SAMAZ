import os

DATA_DIR = "data"
MODELS_DIR = "models"
CACHE_DIR = "cache"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

DEFAULT_TICKERS = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"]
FORECAST_DAYS = 30
LOOKBACK_DAYS = 180
EPOCHS = 50
BATCH_SIZE = 32
