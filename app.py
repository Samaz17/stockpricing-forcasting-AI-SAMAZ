import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from agent import StockForecastingAgent
import config

st.set_page_config(
    page_title="Stock Price Forecaster AI Agent",
    page_icon="📈",
    layout="wide"
)

st.title("📈 AI Stock Price Forecasting Agent")
st.markdown("*Powered by ML Models & Market Analysis*")

if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'agent' not in st.session_state:
    st.session_state.agent = None
    st.session_state.ticker = None
    st.session_state.data = None
    st.session_state.analysis = None
    st.session_state.forecast = None

def initialize_agent(ticker: str):
    if st.session_state.ticker != ticker:
        agent = StockForecastingAgent(ticker)
        st.session_state.agent = agent
        st.session_state.ticker = ticker
        st.session_state.data = None
        st.session_state.analysis = None
        st.session_state.forecast = None
    return st.session_state.agent

def get_chatbot_response(user_input: str) -> str:
    """
    Generate response based on available data and user query.
    """
    if st.session_state.agent is None:
        return "Please run the analysis first by entering a ticker and clicking 'Run Analysis'."
    
    query = user_input.lower()
    
    if any(word in query for word in ['hello', 'hi', 'hey', 'start']):
        return f"Hello! I'm your stock analysis assistant. I've analyzed {st.session_state.ticker}. Ask me about the forecast, trends, or investment insights!"
    
    if 'current price' in query or 'price now' in query or 'stock price' in query:
        if st.session_state.analysis:
            price = st.session_state.analysis['current_price']
            return f"The current price of {st.session_state.ticker} is ${price:.2f}."
        return "Please run the analysis first."
    
    if 'forecast' in query or 'prediction' in query or 'predict' in query:
        if st.session_state.forecast is not None and st.session_state.analysis:
            current = st.session_state.analysis['current_price']
            last_forecast = st.session_state.forecast['Predicted_Price'].iloc[-1]
            change = ((last_forecast / current) - 1) * 100
            direction = "up" if change > 0 else "down"
            return f"Based on my analysis, {st.session_state.ticker} is predicted to go {direction} {abs(change):.2f}% over the next {len(st.session_state.forecast)} days. Current price: ${current:.2f}, Forecast: ${last_forecast:.2f}."
        return "Please run the analysis first to see the forecast."
    
    if 'trend' in query or 'bullish' in query or 'bearish' in query:
        if st.session_state.analysis:
            trend = st.session_state.analysis['trend']
            strength = st.session_state.analysis['trend_strength']
            return f"{st.session_state.ticker} shows a {strength} {trend} trend. SMA20: ${st.session_state.analysis['sma_20']:.2f}, SMA50: ${st.session_state.analysis['sma_50']:.2f}."
        return "Please run the analysis first."
    
    if 'support' in query or 'resistance' in query:
        if st.session_state.analysis:
            support = st.session_state.analysis['support_levels']
            resistance = st.session_state.analysis['resistance_levels']
            support_str = ', '.join([f'${s:.2f}' for s in support])
            resistance_str = ', '.join([f'${r:.2f}' for r in resistance])
            return f"Support levels for {st.session_state.ticker}: {support_str}\nResistance levels: {resistance_str}"
        return "Please run the analysis first."
    
    if 'volatility' in query or 'risk' in query:
        if st.session_state.analysis:
            vol = st.session_state.analysis['volatility']
            risk = "high" if vol > 3 else "moderate" if vol > 1.5 else "low"
            return f"The volatility of {st.session_state.ticker} is {vol:.2f}%, which indicates a {risk} risk level."
        return "Please run the analysis first."
    
    if 'volume' in query:
        if st.session_state.analysis:
            vol_ratio = st.session_state.analysis['volume_ratio']
            activity = "above" if vol_ratio > 1 else "below"
            return f"Trading volume is {activity} average ({vol_ratio:.2f}x)."
        return "Please run the analysis first."
    
    if 'recommendation' in query or 'should i buy' in query or 'advice' in query or 'insight' in query:
        if st.session_state.analysis and st.session_state.forecast is not None:
            trend = st.session_state.analysis['trend']
            returns_30d = st.session_state.analysis['returns_30d']
            last_forecast = st.session_state.forecast['Predicted_Price'].iloc[-1]
            current = st.session_state.analysis['current_price']
            change = ((last_forecast / current) - 1) * 100
            
            if trend == "BULLISH" and change > 5:
                return f"📈 **Buy Signal**: {st.session_state.ticker} shows strong bullish indicators with positive momentum. The 30-day forecast suggests {change:.1f}% potential gain. Consider a cautious buy with stop-loss at support levels."
            elif trend == "BULLISH":
                return f"👀 **Hold**: {st.session_state.ticker} shows positive trends but modest gains expected. Hold or accumulate on dips."
            elif trend == "BEARISH" and change < -5:
                return f"⚠️ **Sell Signal**: {st.session_state.ticker} shows bearish trends with potential {abs(change):.1f}% decline. Consider reducing position or setting stop-loss."
            else:
                return f"➡️ **Neutral**: {st.session_state.ticker} shows mixed signals. Wait for clearer trends before making decisions."
        return "Please run the analysis first."
    
    if 'performance' in query or 'accuracy' in query or 'model' in query:
        if st.session_state.agent:
            try:
                metrics = st.session_state.agent.model.evaluate(st.session_state.data)
                if 'error' not in metrics:
                    return f"Model Performance:\n- Train MAE: ${metrics['train_mae']:.2f}\n- Validation MAE: ${metrics['val_mae']:.2f}\n- MAPE: {metrics['val_mape']:.2f}%"
            except:
                pass
        return "Please run the analysis first to see model performance."
    
    if 'return' in query or 'gain' in query:
        if st.session_state.analysis:
            r1 = st.session_state.analysis['returns_1d']
            r5 = st.session_state.analysis['returns_5d']
            r30 = st.session_state.analysis['returns_30d']
            return f"{st.session_state.ticker} Returns:\n- 1-Day: {r1:+.2f}%\n- 5-Day: {r5:+.2f}%\n- 30-Day: {r30:+.2f}%"
        return "Please run the analysis first."
    
    if 'help' in query or 'what can you' in query:
        return """I can help you with:
- 📊 **Current price** and stock information
- 🔮 **Price forecasts** and predictions
- 📈 **Trend analysis** (bullish/bearish)
- 💰 **Support and resistance** levels
- 📉 **Volatility and risk** assessment
- 📊 **Trading volume** analysis
- 💡 **Investment recommendations**
- 📋 **Model performance** metrics

Just ask me anything about the analyzed stock!"""
    
    if 'next day' in query or 'tomorrow' in query:
        if st.session_state.forecast is not None:
            next_day = st.session_state.forecast['Predicted_Price'].iloc[0]
            current = st.session_state.analysis['current_price']
            change = ((next_day / current) - 1) * 100
            return f"Tomorrow's predicted price for {st.session_state.ticker}: ${next_day:.2f} ({change:+.2f}% from current)."
        return "Please run the analysis first."
    
    if 'average' in query:
        if st.session_state.forecast is not None:
            avg = st.session_state.forecast['Predicted_Price'].mean()
            return f"The average forecast price over the period is ${avg:.2f}."
        return "Please run the analysis first."
    
    if 'min' in query or 'maximum' in query or 'lowest' in query or 'highest' in query:
        if st.session_state.forecast is not None:
            min_p = st.session_state.forecast['Predicted_Price'].min()
            max_p = st.session_state.forecast['Predicted_Price'].max()
            return f"Forecast range for {st.session_state.ticker}:\n- Lowest: ${min_p:.2f}\n- Highest: ${max_p:.2f}"
        return "Please run the analysis first."
    
    return f"I can answer questions about {st.session_state.ticker}'s price, forecast, trends, support/resistance levels, and provide investment insights. What would you like to know?"

def plot_price_history(data: pd.DataFrame):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['Close'],
        mode='lines',
        name='Close Price',
        line=dict(color='#2196F3', width=2)
    ))
    
    if 'SMA_20' in data.columns:
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data['SMA_20'],
            mode='lines',
            name='SMA 20',
            line=dict(color='#FF9800', width=1)
        ))
    
    if 'SMA_50' in data.columns:
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data['SMA_50'],
            mode='lines',
            name='SMA 50',
            line=dict(color='#E91E63', width=1)
        ))
    
    fig.update_layout(
        title="Stock Price History",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        template="plotly_dark",
        height=500,
        hovermode="x unified"
    )
    
    return fig

def plot_forecast(data: pd.DataFrame, forecast: np.ndarray, forecast_days: int):
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=data.index[-60:],
        y=data['Close'].iloc[-60:],
        mode='lines',
        name='Historical',
        line=dict(color='#2196F3', width=2)
    ))
    
    last_date = data.index[-1]
    forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_days)]
    
    volatility = data['Returns'].std()
    confidence = 1.96 * volatility * np.sqrt(np.arange(1, forecast_days + 1))
    
    fig.add_trace(go.Scatter(
        x=forecast_dates,
        y=forecast,
        mode='lines',
        name='Forecast',
        line=dict(color='#4CAF50', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_dates,
        y=forecast + confidence * data['Close'].iloc[-1],
        mode='lines',
        name='Upper Band',
        line=dict(color='#4CAF50', width=0.5),
        opacity=0.3
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_dates,
        y=forecast - confidence * data['Close'].iloc[-1],
        mode='lines',
        name='Lower Band',
        line=dict(color='#4CAF50', width=0.5),
        opacity=0.3,
        fill='tonexty'
    ))
    
    fig.update_layout(
        title=f"Price Forecast - Next {forecast_days} Days",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        template="plotly_dark",
        height=500,
        hovermode="x unified"
    )
    
    return fig

def plot_volume(data: pd.DataFrame):
    fig = go.Figure()
    
    colors = ['#4CAF50' if data['Close'].iloc[i] >= data['Open'].iloc[i] else '#F44336' 
              for i in range(len(data))]
    
    fig.add_trace(go.Bar(
        x=data.index,
        y=data['Volume'],
        name='Volume',
        marker_color=colors,
        opacity=0.7
    ))
    
    if 'Volume_SMA' in data.columns:
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data['Volume_SMA'],
            mode='lines',
            name='Volume SMA',
            line=dict(color='#FF9800', width=1)
        ))
    
    fig.update_layout(
        title="Trading Volume",
        xaxis_title="Date",
        yaxis_title="Volume",
        template="plotly_dark",
        height=300
    )
    
    return fig

def main():
    tab1, tab2 = st.tabs(["📊 Analysis", "💬 Chat"])
    
    with tab1:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            ticker_input = st.text_input(
                "Enter Stock Ticker Symbol",
                value="AAPL",
                placeholder="e.g., AAPL, GOOGL, TSLA"
            ).upper()
        
        with col2:
            forecast_days = st.slider("Forecast Days", min_value=7, max_value=90, value=30)
        
        col_train1, col_train2 = st.columns([1, 1])
        
        with col_train1:
            lookback_days = st.slider("Historical Data (Days)", min_value=90, max_value=365, value=180)
        
        with col_train2:
            model_trained = st.checkbox("Use pre-trained model", value=False)
        
        if st.button("🚀 Run AI Agent Analysis", type="primary", use_container_width=True):
            with st.spinner("Fetching market data..."):
                agent = initialize_agent(ticker_input)
                
                try:
                    with st.spinner("Loading historical data..."):
                        data = agent.fetch_and_prepare_data(lookback_days)
                        st.session_state.data = data
                    
                    with st.spinner("Analyzing market trends..."):
                        analysis = agent.analyze_trends()
                        st.session_state.analysis = analysis
                    
                    if not model_trained:
                        with st.spinner("Training model (this may take a few minutes)..."):
                            train_results = agent.train()
                            st.session_state.train_results = train_results
                            st.success(f"Model trained! Validation MAE: ${train_results['val_mae']:.2f}")
                    else:
                        st.info("Using pre-trained model for predictions.")
                    
                    with st.spinner("Generating price forecast..."):
                        forecast_df = agent.forecast_prices(forecast_days)
                        st.session_state.forecast = forecast_df
                    
                    with st.spinner("Generating AI insights..."):
                        insights = agent.generate_insights()
                        st.session_state.insights = insights
                    
                    st.success(f"Analysis complete for {ticker_input}!")
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    return
        
        if st.session_state.get('data') is not None:
            st.markdown("---")
            st.subheader("📊 Market Overview")
            
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            
            with col_m1:
                current_price = st.session_state.analysis['current_price']
                st.metric("Current Price", f"${current_price:.2f}")
            
            with col_m2:
                returns_1d = st.session_state.analysis['returns_1d']
                st.metric("1-Day Return", f"{returns_1d:+.2f}%")
            
            with col_m3:
                trend = st.session_state.analysis['trend']
                trend_icon = "📈" if trend == "BULLISH" else ("📉" if trend == "BEARISH" else "➡️")
                st.metric("Trend", f"{trend_icon} {trend}")
            
            with col_m4:
                volatility = st.session_state.analysis['volatility']
                st.metric("Volatility", f"{volatility:.2f}%")
            
            st.plotly_chart(plot_price_history(st.session_state.data), use_container_width=True)
            st.plotly_chart(plot_volume(st.session_state.data), use_container_width=True)
            
            st.markdown("---")
            st.subheader("🔮 Price Forecast")
            
            if st.session_state.get('forecast') is not None:
                st.plotly_chart(
                    plot_forecast(st.session_state.data, st.session_state.forecast['Predicted_Price'].values, forecast_days),
                    use_container_width=True
                )
                
                col_f1, col_f2, col_f3 = st.columns(3)
                
                with col_f1:
                    last_price = st.session_state.analysis['current_price']
                    first_forecast = st.session_state.forecast['Predicted_Price'].iloc[0]
                    st.metric("Next Day Forecast", f"${first_forecast:.2f}", 
                             f"{((first_forecast/last_price)-1)*100:+.2f}%")
                
                with col_f2:
                    last_forecast = st.session_state.forecast['Predicted_Price'].iloc[-1]
                    st.metric(f"{forecast_days}-Day Forecast", f"${last_forecast:.2f}",
                             f"{((last_forecast/last_price)-1)*100:+.2f}%")
                
                with col_f3:
                    avg_forecast = st.session_state.forecast['Predicted_Price'].mean()
                    st.metric("Average Forecast", f"${avg_forecast:.2f}")
            
            st.markdown("---")
            st.subheader("💡 AI Agent Insights")
            
            if st.session_state.get('insights'):
                for insight in st.session_state.insights:
                    st.write(f"- {insight}")
            
            st.markdown("---")
            st.subheader("📈 Model Performance")
            
            if st.session_state.get('data') is not None:
                try:
                    metrics = st.session_state.agent.model.evaluate(st.session_state.data)
                    if 'error' not in metrics:
                        col_p1, col_p2, col_p3 = st.columns(3)
                        with col_p1:
                            st.metric("Train MAE", f"${metrics['train_mae']:.2f}")
                        with col_p2:
                            st.metric("Validation MAE", f"${metrics['val_mae']:.2f}")
                        with col_p3:
                            st.metric("MAPE", f"{metrics['val_mape']:.2f}%")
                    else:
                        st.info("Train the model to see performance metrics.")
                except Exception:
                    st.warning("Unable to load model metrics.")
            
            with st.expander("📋 Raw Forecast Data"):
                if st.session_state.get('forecast') is not None:
                    st.dataframe(st.session_state.forecast.style.format({'Predicted_Price': '${:.2f}'}))
    
    with tab2:
        st.subheader("💬 Stock Analysis Chatbot")
        
        if st.session_state.agent is None:
            st.info("👆 Run the analysis first in the 'Analysis' tab, then come back here to chat!")
        else:
            st.success(f"Chatbot ready for {st.session_state.ticker}! Ask me anything about the analysis.")
        
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        if prompt := st.chat_input("Ask about the stock analysis..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = get_chatbot_response(prompt)
                    st.markdown(response)
            
            st.session_state.messages.append({"role": "assistant", "content": response})
        
        if st.session_state.messages:
            if st.button("🗑️ Clear Chat History"):
                st.session_state.messages = []
                st.rerun()

if __name__ == "__main__":
    main()
