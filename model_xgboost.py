"""
XGBoost Model for Group E (1.25% of dataset)
Forecasting model using XGBoost with feature engineering and uncertainty estimation
"""

import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from typing import Dict, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class XGBoostPredictor:
    """XGBoost Model wrapper with train/predict interface"""
    
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1, 
                 subsample=0.8, colsample_bytree=0.8, random_state=42,
                 lag_features=True, rolling_features=True, max_lag=5, rolling_windows=[3, 7, 14]):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        
        # Feature engineering parameters
        self.lag_features = lag_features
        self.rolling_features = rolling_features
        self.max_lag = max_lag
        self.rolling_windows = rolling_windows
        
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.training_metrics = {}
        
    def _create_lag_features(self, df: pd.DataFrame, target_col: str, max_lag: int) -> pd.DataFrame:
        """Create lagged features for time series"""
        df_lagged = df.copy()
        
        for lag in range(1, max_lag + 1):
            df_lagged[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        
        return df_lagged
    
    def _create_rolling_features(self, df: pd.DataFrame, target_col: str, windows: List[int]) -> pd.DataFrame:
        """Create rolling statistical features"""
        df_rolling = df.copy()
        
        for window in windows:
            # Rolling mean
            df_rolling[f'{target_col}_rolling_mean_{window}'] = df[target_col].rolling(window=window).mean()
            
            # Rolling standard deviation
            df_rolling[f'{target_col}_rolling_std_{window}'] = df[target_col].rolling(window=window).std()
            
            # Rolling min/max
            df_rolling[f'{target_col}_rolling_min_{window}'] = df[target_col].rolling(window=window).min()
            df_rolling[f'{target_col}_rolling_max_{window}'] = df[target_col].rolling(window=window).max()
            
            # Rolling quantiles
            df_rolling[f'{target_col}_rolling_q25_{window}'] = df[target_col].rolling(window=window).quantile(0.25)
            df_rolling[f'{target_col}_rolling_q75_{window}'] = df[target_col].rolling(window=window).quantile(0.75)
        
        return df_rolling
    
    def _engineer_features(self, df: pd.DataFrame, target_col='amount_btc') -> pd.DataFrame:
        """Engineer features for XGBoost"""
        df_features = df.copy()
        
        # Create lag features if enabled
        if self.lag_features and target_col in df.columns:
            df_features = self._create_lag_features(df_features, target_col, self.max_lag)
        
        # Create rolling features if enabled
        if self.rolling_features and target_col in df.columns:
            df_features = self._create_rolling_features(df_features, target_col, self.rolling_windows)
        
        # Create additional derived features
        if target_col in df.columns:
            # Price change features
            df_features[f'{target_col}_pct_change'] = df[target_col].pct_change()
            df_features[f'{target_col}_diff'] = df[target_col].diff()
            
            # Volatility features
            df_features[f'{target_col}_volatility_7'] = df[target_col].rolling(7).std()
            df_features[f'{target_col}_volatility_30'] = df[target_col].rolling(30).std()
            
            # Trend features
            df_features[f'{target_col}_trend_7'] = df[target_col].rolling(7).mean() / df[target_col].rolling(7).mean().shift(1) - 1
            df_features[f'{target_col}_trend_30'] = df[target_col].rolling(30).mean() / df[target_col].rolling(30).mean().shift(1) - 1
        
        # Handle categorical features
        categorical_columns = df_features.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col != 'address':  # Skip address column
                try:
                    le = LabelEncoder()
                    df_features[f'{col}_encoded'] = le.fit_transform(df_features[col].astype(str))
                except Exception as e:
                    logger.warning(f"Could not encode categorical column {col}: {e}")
        
        # Fill missing values
        numeric_columns = df_features.select_dtypes(include=[np.number]).columns
        df_features[numeric_columns] = df_features[numeric_columns].fillna(0)
        
        return df_features
    
    def _prepare_training_data(self, df: pd.DataFrame, target_col='amount_btc') -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare data for XGBoost training"""
        # Engineer features
        df_features = self._engineer_features(df, target_col)
        
        # Select feature columns (exclude target and address)
        feature_columns = [col for col in df_features.columns 
                          if col not in ['address', target_col] and df_features[col].dtype in ['float64', 'int64']]
        
        # Prepare features and target
        X = df_features[feature_columns].values
        y = df_features[target_col].values if target_col in df_features.columns else np.zeros(len(df_features))
        
        # Remove rows with NaN values
        valid_mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X = X[valid_mask]
        y = y[valid_mask]
        
        return X, y, feature_columns
    
    def train(self, df: pd.DataFrame, save_path: str, validation_split: float = 0.2, **kwargs) -> Dict:
        """
        Train XGBoost model
        
        Args:
            df: Training dataframe with features and target
            save_path: Path to save model artifacts
            validation_split: Fraction of data to use for validation
            **kwargs: Additional XGBoost parameters
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Starting XGBoost training with {len(df)} samples")
        
        try:
            # Prepare training data
            X, y, feature_columns = self._prepare_training_data(df)
            
            if len(X) == 0:
                raise ValueError("No valid training data after feature engineering")
            
            self.feature_columns = feature_columns
            
            # Split data
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=validation_split, random_state=self.random_state
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            
            # Create XGBoost model
            self.model = xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                random_state=self.random_state,
                **kwargs
            )
            
            # Train model
            self.model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_train_scaled, y_train), (X_val_scaled, y_val)],
                eval_metric='rmse',
                verbose=False
            )
            
            # Make predictions
            train_pred = self.model.predict(X_train_scaled)
            val_pred = self.model.predict(X_val_scaled)
            
            # Calculate metrics
            train_mae = mean_absolute_error(y_train, train_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
            val_mae = mean_absolute_error(y_val, val_pred)
            val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
            
            self.training_metrics = {
                'train_mae': float(train_mae),
                'train_rmse': float(train_rmse),
                'val_mae': float(val_mae),
                'val_rmse': float(val_rmse),
                'n_estimators': self.n_estimators,
                'max_depth': self.max_depth,
                'learning_rate': self.learning_rate,
                'subsample': self.subsample,
                'colsample_bytree': self.colsample_bytree,
                'lag_features': self.lag_features,
                'rolling_features': self.rolling_features,
                'max_lag': self.max_lag,
                'rolling_windows': self.rolling_windows,
                'n_features': len(feature_columns),
                'n_train_samples': len(X_train),
                'n_val_samples': len(X_val),
                'feature_columns': feature_columns,
                'feature_importance': dict(zip(feature_columns, self.model.feature_importances_))
            }
            
            # Save model artifacts
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # Save XGBoost model
            with open(save_path, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'scaler': self.scaler,
                    'feature_columns': feature_columns,
                    'model_config': {
                        'n_estimators': self.n_estimators,
                        'max_depth': self.max_depth,
                        'learning_rate': self.learning_rate,
                        'subsample': self.subsample,
                        'colsample_bytree': self.colsample_bytree,
                        'random_state': self.random_state,
                        'lag_features': self.lag_features,
                        'rolling_features': self.rolling_features,
                        'max_lag': self.max_lag,
                        'rolling_windows': self.rolling_windows
                    }
                }, f)
            
            logger.info(f"XGBoost training completed. Train MAE: {train_mae:.4f}, Val MAE: {val_mae:.4f}")
            
            return self.training_metrics
            
        except Exception as e:
            logger.error(f"XGBoost training failed: {str(e)}")
            raise
    
    def predict(self, df: pd.DataFrame, model_path: str, uncertainty_samples: int = 100) -> pd.DataFrame:
        """
        Make predictions with uncertainty estimation
        
        Args:
            df: Dataframe with features
            model_path: Path to saved model
            uncertainty_samples: Number of samples for uncertainty estimation
            
        Returns:
            DataFrame with predictions and uncertainty
        """
        logger.info(f"Making XGBoost predictions with {len(df)} samples")
        
        try:
            # Load model
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            
            # Engineer features for prediction
            df_features = self._engineer_features(df, target_col='amount_btc')
            
            # Prepare features
            X = df_features[self.feature_columns].fillna(0).values
            
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            # Make predictions
            predictions = self.model.predict(X_scaled)
            
            # Estimate uncertainty using prediction intervals
            # For XGBoost, we can use the standard deviation of historical residuals
            # or implement quantile regression for proper uncertainty estimation
            
            # Simple uncertainty estimation based on feature complexity and model confidence
            # In practice, you might want to use XGBoost's quantile regression or ensemble methods
            
            # Calculate feature complexity (variance in features)
            feature_variance = np.var(X_scaled, axis=1)
            
            # Estimate uncertainty based on feature variance and prediction magnitude
            base_uncertainty = np.abs(predictions) * 0.1  # 10% of prediction
            variance_uncertainty = feature_variance * 0.5  # Scale feature variance
            uncertainty = base_uncertainty + variance_uncertainty
            
            # Ensure minimum uncertainty
            uncertainty = np.maximum(uncertainty, 0.01)
            
            # Create results dataframe
            results = df.copy()
            results['yhat'] = predictions
            results['sigma'] = uncertainty
            results['z'] = np.where(uncertainty > 0, 
                                  (results.get('amount_btc', 0) - predictions) / uncertainty, 
                                  0)
            
            # Add explainability features
            results['model_confidence'] = 1.0 / (1.0 + uncertainty)  # Higher confidence = lower uncertainty
            results['cluster_label'] = 'xgboost_group_e'
            results['top_features'] = str(self.feature_columns[:5]) if self.feature_columns else 'none'
            
            # Add XGBoost-specific features
            results['feature_variance'] = feature_variance
            results['prediction_magnitude'] = np.abs(predictions)
            
            # Add feature importance for explainability
            if hasattr(self.model, 'feature_importances_'):
                top_features = sorted(zip(self.feature_columns, self.model.feature_importances_), 
                                    key=lambda x: x[1], reverse=True)[:5]
                results['top_important_features'] = str([f[0] for f in top_features])
            else:
                results['top_important_features'] = 'unknown'
            
            logger.info(f"XGBoost predictions completed. Mean uncertainty: {np.mean(uncertainty):.4f}")
            
            return results
            
        except Exception as e:
            logger.error(f"XGBoost prediction failed: {str(e)}")
            # Return fallback predictions
            results = df.copy()
            results['yhat'] = 0.0
            results['sigma'] = 1.0
            results['z'] = 0.0
            results['model_confidence'] = 0.5
            results['cluster_label'] = 'xgboost_group_e'
            results['top_features'] = 'fallback'
            results['feature_variance'] = 1.0
            results['prediction_magnitude'] = 0.0
            results['top_important_features'] = 'unknown'
            return results

def main():
    """Example usage and testing"""
    import pandas as pd
    import numpy as np
    
    # Create sample data for testing
    np.random.seed(42)
    n_samples = 1000
    
    # Create time series data with trend and features
    dates = pd.date_range('2024-01-01', periods=n_samples, freq='H')
    trend = np.linspace(0, 1, n_samples)
    seasonal = 0.1 * np.sin(2 * np.pi * np.arange(n_samples) / 24)  # Daily seasonality
    noise = np.random.normal(0, 0.05, n_samples)
    
    sample_data = pd.DataFrame({
        'address': [f'addr_{i}' for i in range(n_samples)],
        'timestamp': dates,
        'amount_btc': trend + seasonal + noise,
        'feature_1': np.random.normal(0, 1, n_samples),
        'feature_2': np.random.normal(0, 1, n_samples),
        'feature_3': np.random.normal(0, 1, n_samples),
        'std_btc_30': np.random.exponential(0.05, n_samples),
        'category': np.random.choice(['A', 'B', 'C'], n_samples)
    })
    
    # Initialize model
    model = XGBoostPredictor(
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        lag_features=True,
        rolling_features=True,
        max_lag=3,
        rolling_windows=[3, 7]
    )
    
    # Train model
    metrics = model.train(sample_data, 'models/xgboost_test.pkl')
    print("Training Metrics:", metrics)
    
    # Make predictions
    predictions = model.predict(sample_data, 'models/xgboost_test.pkl')
    print("Prediction columns:", predictions.columns.tolist())
    print("Sample predictions:", predictions[['yhat', 'sigma', 'z', 'feature_variance']].head())

if __name__ == "__main__":
    main()


