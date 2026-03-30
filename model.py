import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
import os
import joblib
import config
from data_fetcher import create_sequences

class StockPriceModel:
    def __init__(self, ticker: str):
        self.ticker = ticker
        self.model: dict = {}
        self.scaler_features = StandardScaler()
        self.scaler_target = MinMaxScaler(feature_range=(0, 1))
        self.seq_length = 60
        self.model_path = os.path.join(config.MODELS_DIR, f"{ticker}_model.joblib")
        self.feature_columns = None
    
    def prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Prepare feature matrix for training.
        """
        feature_cols = ['Close', 'Returns', 'Log_Returns', 'SMA_5', 'SMA_10', 'SMA_20', 
                       'STD_5', 'STD_10', 'STD_20', 'High_Low_Ratio', 'Close_Open_Ratio', 
                       'Volume_Ratio']
        
        self.feature_columns = [col for col in feature_cols if col in df.columns]
        
        features = df[self.feature_columns].values
        scaled_features = self.scaler_features.fit_transform(features)
        
        return scaled_features
    
    def prepare_target(self, close_prices: np.ndarray):
        """
        Prepare target variable (next day close price).
        """
        return self.scaler_target.fit_transform(close_prices.reshape(-1, 1)).flatten()
    
    def create_multi_step_sequences(self, X: np.ndarray, y: np.ndarray, seq_length: int = 30):
        """
        Create sequences for multi-step forecasting.
        """
        X_seq, y_seq = [], []
        for i in range(seq_length, len(X)):
            X_seq.append(X[i-seq_length:i])
            y_seq.append(y[i])
        return np.array(X_seq), np.array(y_seq)
    
    def build_model(self):
        """
        Build ensemble model.
        """
        self.model = {
            'gb': GradientBoostingRegressor(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42
            ),
            'rf': RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42
            ),
            'ridge': Ridge(alpha=1.0)
        }
    
    def prepare_data(self, df: pd.DataFrame):
        """
        Prepare data for training.
        """
        df = df.copy()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        
        scaled_features = self.prepare_features(df)
        
        close_prices = df['Close'].values.reshape(-1, 1)
        target = self.prepare_target(close_prices)
        
        X_seq, y_seq = self.create_multi_step_sequences(scaled_features, target, self.seq_length)
        
        train_size = int(len(X_seq) * 0.8)
        X_train, X_val = X_seq[:train_size], X_seq[train_size:]
        y_train, y_val = y_seq[:train_size], y_seq[train_size:]
        
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_val_flat = X_val.reshape(X_val.shape[0], -1)
        
        return X_train_flat, y_train, X_val_flat, y_val, scaled_features[-self.seq_length:]
    
    def train(self, df: pd.DataFrame, verbose: int = 1):
        """
        Train the model.
        """
        X_train, y_train, X_val, y_val, _ = self.prepare_data(df)
        
        self.build_model()
        
        for name, model in self.model.items():  # type: ignore
            if verbose:
                print(f"Training {name}...")
            model.fit(X_train, y_train)
        
        train_pred = self.predict_from_features(X_train, self.scaler_target)
        val_pred = self.predict_from_features(X_val, self.scaler_target)
        
        y_train_unscaled = self.scaler_target.inverse_transform(y_train.reshape(-1, 1)).flatten()
        y_val_unscaled = self.scaler_target.inverse_transform(y_val.reshape(-1, 1)).flatten()
        
        train_mae = np.mean(np.abs(train_pred - y_train_unscaled))
        val_mae = np.mean(np.abs(val_pred - y_val_unscaled))
        
        if verbose:
            print(f"Train MAE: {train_mae:.2f}")
            print(f"Val MAE: {val_mae:.2f}")
        
        joblib.dump({
            'model': self.model,
            'scaler_features': self.scaler_features,
            'scaler_target': self.scaler_target,
            'feature_columns': self.feature_columns,
            'seq_length': self.seq_length
        }, self.model_path)
        
        return {'train_mae': train_mae, 'val_mae': val_mae}
    
    def predict_from_features(self, X: np.ndarray, scaler) -> np.ndarray:
        """
        Make predictions from flattened feature sequences.
        """
        model_dict = self.model  # type: ignore
        gb_pred = model_dict['gb'].predict(X)
        rf_pred = model_dict['rf'].predict(X)
        ridge_pred = model_dict['ridge'].predict(X)
        
        ensemble_pred = 0.4 * gb_pred + 0.4 * rf_pred + 0.2 * ridge_pred
        
        return scaler.inverse_transform(ensemble_pred.reshape(-1, 1)).flatten()
    
    def predict(self, df: pd.DataFrame, days: int = 30) -> np.ndarray:
        """
        Forecast future prices.
        """
        if os.path.exists(self.model_path):
            saved = joblib.load(self.model_path)
            self.model = saved['model']
            self.scaler_features = saved['scaler_features']
            self.scaler_target = saved['scaler_target']
            self.feature_columns = saved['feature_columns']
            self.seq_length = saved['seq_length']
        else:
            self.train(df, verbose=0)
            saved = joblib.load(self.model_path)
            self.model = saved['model']
            self.scaler_features = saved['scaler_features']
            self.scaler_target = saved['scaler_target']
            self.feature_columns = saved['feature_columns']
        
        df = df.copy()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        
        scaled_features = self.scaler_features.transform(df[self.feature_columns].values)
        
        last_sequence = scaled_features[-self.seq_length:]
        predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(days):
            X = current_sequence.reshape(1, -1)
            
            model_dict = self.model  # type: ignore
            gb_pred = model_dict['gb'].predict(X)[0]
            rf_pred = model_dict['rf'].predict(X)[0]
            ridge_pred = model_dict['ridge'].predict(X)[0]
            
            pred = 0.4 * gb_pred + 0.4 * rf_pred + 0.2 * ridge_pred
            
            predictions.append(pred)
            
            last_close_scaled = self.scaler_target.inverse_transform([[pred]])[0, 0]
            
            new_features = current_sequence[-1].copy()
            new_features[0] = pred
            
            current_sequence = np.vstack([current_sequence[1:], new_features])
        
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = self.scaler_target.inverse_transform(predictions)
        
        return predictions.flatten()
    
    def evaluate(self, df: pd.DataFrame) -> dict:
        """
        Evaluate model performance.
        """
        if not os.path.exists(self.model_path):
            return {"error": "Model not trained yet"}
        
        X_train, y_train, X_val, y_val, _ = self.prepare_data(df)
        
        train_pred = self.predict_from_features(X_train, self.scaler_target)
        val_pred = self.predict_from_features(X_val, self.scaler_target)
        
        y_train_unscaled = self.scaler_target.inverse_transform(y_train.reshape(-1, 1)).flatten()
        y_val_unscaled = self.scaler_target.inverse_transform(y_val.reshape(-1, 1)).flatten()
        
        train_mae = np.mean(np.abs(train_pred - y_train_unscaled))
        val_mae = np.mean(np.abs(val_pred - y_val_unscaled))
        val_mape = np.mean(np.abs((y_val_unscaled - val_pred) / y_val_unscaled)) * 100
        
        return {
            "train_mae": train_mae,
            "val_mae": val_mae,
            "val_mape": val_mape
        }
