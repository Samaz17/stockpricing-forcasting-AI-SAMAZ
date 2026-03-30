import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from data_fetcher import load_stock_data
from model import StockPriceModel
import config

class StockForecastingAgent:
    """
    AI Agent for stock price forecasting with reasoning capabilities.
    """
    
    def __init__(self, ticker: str):
        self.ticker = ticker.upper()
        self.model = StockPriceModel(ticker)
        self.data = None
        self.forecast = None
        self.analysis = {}
    
    def fetch_and_prepare_data(self, lookback_days: int = None) -> pd.DataFrame:
        """
        Fetch and prepare stock data.
        """
        if lookback_days is None:
            lookback_days = config.LOOKBACK_DAYS
        
        self.data = load_stock_data(self.ticker, lookback_days)
        return self.data
    
    def analyze_trends(self) -> Dict:
        """
        Analyze current market trends and patterns.
        """
        if self.data is None:
            self.fetch_and_prepare_data()
        
        df = self.data.copy()
        
        current_price = df['Close'].iloc[-1]
        sma_20 = df['SMA_20'].iloc[-1]
        sma_50 = df['SMA_50'].iloc[-1]
        
        returns_1d = df['Returns'].iloc[-1] * 100
        returns_5d = ((df['Close'].iloc[-1] / df['Close'].iloc[-6]) - 1) * 100 if len(df) > 5 else 0
        returns_30d = ((df['Close'].iloc[-1] / df['Close'].iloc[-31]) - 1) * 100 if len(df) > 30 else 0
        
        volatility = df['Returns'].std() * 100
        volume_ratio = df['Volume'].iloc[-1] / df['Volume_SMA'].iloc[-1]
        
        if sma_20 > sma_50:
            trend = "BULLISH"
            trend_strength = "STRONG" if (sma_20 / sma_50 - 1) > 0.02 else "MODERATE"
        elif sma_20 < sma_50:
            trend = "BEARISH"
            trend_strength = "STRONG" if (1 - sma_20 / sma_50) > 0.02 else "MODERATE"
        else:
            trend = "NEUTRAL"
            trend_strength = "WEAK"
        
        support_levels = self._calculate_support_levels(df)
        resistance_levels = self._calculate_resistance_levels(df)
        
        self.analysis = {
            "current_price": current_price,
            "sma_20": sma_20,
            "sma_50": sma_50,
            "returns_1d": returns_1d,
            "returns_5d": returns_5d,
            "returns_30d": returns_30d,
            "volatility": volatility,
            "volume_ratio": volume_ratio,
            "trend": trend,
            "trend_strength": trend_strength,
            "support_levels": support_levels,
            "resistance_levels": resistance_levels
        }
        
        return self.analysis
    
    def _calculate_support_levels(self, df: pd.DataFrame, count: int = 3) -> List[float]:
        """
        Calculate support levels based on historical lows.
        """
        lows = df['Low'].rolling(window=20).min()
        recent_lows = lows.iloc[-50:].dropna().unique()
        recent_lows = np.sort(recent_lows)[:count]
        return recent_lows.tolist()
    
    def _calculate_resistance_levels(self, df: pd.DataFrame, count: int = 3) -> List[float]:
        """
        Calculate resistance levels based on historical highs.
        """
        highs = df['High'].rolling(window=20).max()
        recent_highs = highs.iloc[-50:].dropna().unique()
        recent_highs = np.sort(recent_highs)[-count:]
        return recent_highs.tolist()
    
    def train(self, epochs: int = None, batch_size: int = None) -> Dict:
        """
        Train the forecasting model.
        """
        if self.data is None:
            self.fetch_and_prepare_data()
        
        metrics = self.model.train(self.data)
        
        return {
            "train_mae": metrics['train_mae'],
            "val_mae": metrics['val_mae']
        }
    
    def forecast_prices(self, days: int = None) -> pd.DataFrame:
        """
        Generate price forecast.
        """
        if days is None:
            days = config.FORECAST_DAYS
        
        if self.data is None:
            self.fetch_and_prepare_data()
        
        self.forecast = self.model.predict(self.data, days=days)
        
        last_date = self.data.index[-1]
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(days)]
        
        forecast_df = pd.DataFrame({
            'Date': forecast_dates,
            'Predicted_Price': self.forecast
        })
        forecast_df.set_index('Date', inplace=True)
        
        return forecast_df
    
    def generate_insights(self) -> List[str]:
        """
        Generate AI-powered investment insights.
        """
        if not self.analysis:
            self.analyze_trends()
        
        insights = []
        
        price = self.analysis['current_price']
        trend = self.analysis['trend']
        trend_strength = self.analysis['trend_strength']
        
        if trend == "BULLISH":
            insights.append(f"📈 {self.ticker} shows a {trend_strength} BULLISH trend. SMA20 ({self.analysis['sma_20']:.2f}) is above SMA50 ({self.analysis['sma_50']:.2f}).")
        elif trend == "BEARISH":
            insights.append(f"📉 {self.ticker} shows a {trend_strength} BEARISH trend. SMA20 ({self.analysis['sma_20']:.2f}) is below SMA50 ({self.analysis['sma_50']:.2f}).")
        else:
            insights.append(f"➡️ {self.ticker} shows NEUTRAL trading activity.")
        
        if self.analysis['returns_1d'] > 2:
            insights.append(f"Strong daily momentum: +{self.analysis['returns_1d']:.2f}% today.")
        elif self.analysis['returns_1d'] < -2:
            insights.append(f"Weak daily momentum: {self.analysis['returns_1d']:.2f}% today.")
        
        if self.analysis['volatility'] > 3:
            insights.append(f"High volatility detected ({self.analysis['volatility']:.2f}%). Consider risk management.")
        elif self.analysis['volatility'] < 1:
            insights.append(f"Low volatility ({self.analysis['volatility']:.2f}%). Stock is stable.")
        
        if self.analysis['volume_ratio'] > 1.5:
            insights.append(f"High trading volume detected ({self.analysis['volume_ratio']:.2f}x average).")
        elif self.analysis['volume_ratio'] < 0.5:
            insights.append(f"Low trading volume ({self.analysis['volume_ratio']:.2f}x average).")
        
        insights.append(f"Support levels: {', '.join([f'${s:.2f}' for s in self.analysis['support_levels']])}")
        insights.append(f"Resistance levels: {', '.join([f'${r:.2f}' for r in self.analysis['resistance_levels']])}")
        
        if self.forecast is not None and len(self.forecast) > 0:
            current = self.analysis['current_price']
            predicted = self.forecast[-1]
            change = ((predicted / current) - 1) * 100
            direction = "UP" if change > 0 else "DOWN"
            insights.append(f"30-day forecast: {direction} {abs(change):.2f}% from current price.")
        
        return insights
    
    def get_full_report(self) -> Dict:
        """
        Generate comprehensive analysis report.
        """
        if self.data is None:
            self.fetch_and_prepare_data()
        
        self.analyze_trends()
        self.forecast_prices()
        insights = self.generate_insights()
        
        return {
            "ticker": self.ticker,
            "analysis": self.analysis,
            "forecast": self.forecast.tolist() if self.forecast is not None else [],
            "insights": insights,
            "model_metrics": self.model.evaluate(self.data)
        }
    
    def run(self) -> Dict:
        """
        Execute the full agent workflow.
        """
        return self.get_full_report()
