# Stock Price Forecasting AI Agent

An AI-powered stock price forecasting agent built with LSTM neural networks, deployed via Streamlit.

## Features

- Real-time stock data fetching via Yahoo Finance
- LSTM-based price prediction model
- Market trend analysis (SMA, volatility, support/resistance levels)
- Interactive visualizations with Plotly
- AI-generated investment insights
- Configurable forecast horizons

## Project Structure

```
samaz/
├── app.py           # Streamlit application
├── agent.py         # AI forecasting agent
├── model.py         # LSTM model implementation
├── data_fetcher.py  # Data retrieval & preprocessing
├── config.py        # Configuration settings
└── requirements.txt # Python dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

## Running the App

```bash
streamlit run app.py
```

## Usage

1. Enter a stock ticker symbol (e.g., AAPL, GOOGL, TSLA)
2. Configure forecast days and historical data range
3. Click "Run AI Agent Analysis"
4. View price charts, forecasts, and AI-generated insights

## Model Architecture

- LSTM layers with dropout for regularization
- Technical indicators: SMA, volatility, volume ratios
- 60-day lookback window for predictions
