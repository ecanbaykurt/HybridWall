"""
ARIMA Model for Group D (1.25% of dataset)
Forecasting model using ARIMA with uncertainty estimation
"""

import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Dict, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ARIMAPredictor:
    """ARIMA Model wrapper with train/predict interface"""
    
    def __init__(self, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0), auto_arima=True):
        self.order = order
        self.seasonal_order = seasonal_order
        self.auto_arima = auto_arima
        self.model = None
        self.fitted_model = None
        self.feature_columns = None
        self.training_metrics = {}
        self.is_stationary = False
        
    def _check_stationarity(self, series: pd.Series) -> bool:
        """Check if time series is stationary using Augmented Dickey-Fuller test"""
        try:
            result = adfuller(series.dropna())
            p_value = result[1]
            return p_value < 0.05  # Stationary if p-value < 0.05
        except Exception as e:
            logger.warning(f"Could not check stationarity: {e}")
            return False
    
    def _make_stationary(self, series: pd.Series) -> Tuple[pd.Series, int]:
        """Make time series stationary by differencing"""
        original_series = series.copy()
        diff_order = 0
        
        while not self._check_stationarity(original_series) and diff_order < 3:
            original_series = original_series.diff().dropna()
            diff_order += 1
        
        return original_series, diff_order
    
    def _auto_arima_selection(self, series: pd.Series) -> Tuple[int, int, int]:
        """Automatically select ARIMA order using simple heuristics"""
        try:
            # Check stationarity
            stationary_series, diff_order = self._make_stationary(series)
            
            if len(stationary_series) < 10:
                return (1, diff_order, 1)
            
            # Simple auto-selection based on series characteristics
            # This is a simplified version - in production, use pmdarima
            
            # Default to (1, d, 1) where d is the differencing order
            ar_order = 1
            ma_order = 1
            
            return (ar_order, diff_order, ma_order)
            
        except Exception as e:
            logger.warning(f"Auto ARIMA selection failed: {e}")
            return (1, 1, 1)
    
    def _prepare_arima_data(self, df: pd.DataFrame, target_col='amount_btc') -> pd.Series:
        """Prepare data for ARIMA training"""
        if target_col not in df.columns:
            # If no target column, use first numeric column
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                target_col = numeric_cols[0]
            else:
                raise ValueError("No numeric target column found")
        
        # Create time series
        series = df[target_col].copy()
        
        # Handle missing values
        series = series.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        return series
    
    def train(self, df: pd.DataFrame, save_path: str, **kwargs) -> Dict:
        """
        Train ARIMA model
        
        Args:
            df: Training dataframe with features and target
            save_path: Path to save model artifacts
            **kwargs: Additional ARIMA parameters
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Starting ARIMA training with {len(df)} samples")
        
        try:
            # Prepare data for ARIMA
            series = self._prepare_arima_data(df)
            
            if len(series) < 10:
                raise ValueError("Insufficient data for ARIMA training")
            
            # Auto-select order if enabled
            if self.auto_arima:
                order = self._auto_arima_selection(series)
                logger.info(f"Auto-selected ARIMA order: {order}")
            else:
                order = self.order
            
            # Split data for validation (last 20% for validation)
            split_idx = int(len(series) * 0.8)
            train_series = series[:split_idx]
            val_series = series[split_idx:]
            
            # Fit ARIMA model
            self.model = ARIMA(train_series, order=order, seasonal_order=self.seasonal_order)
            self.fitted_model = self.model.fit()
            
            # Make predictions on training set
            train_pred = self.fitted_model.fittedvalues
            
            # Calculate training metrics
            train_mae = mean_absolute_error(train_series[order[1]:], train_pred)
            train_rmse = np.sqrt(mean_squared_error(train_series[order[1]:], train_pred))
            
            # Calculate validation metrics if we have validation data
            if len(val_series) > 0:
                try:
                    val_pred = self.fitted_model.forecast(steps=len(val_series))
                    val_mae = mean_absolute_error(val_series, val_pred)
                    val_rmse = np.sqrt(mean_squared_error(val_series, val_pred))
                except Exception as e:
                    logger.warning(f"Validation prediction failed: {e}")
                    val_mae = train_mae
                    val_rmse = train_rmse
            else:
                val_mae = train_mae
                val_rmse = train_rmse
            
            # Store feature columns for explainability
            self.feature_columns = [col for col in df.columns 
                                  if col not in ['address', 'amount_btc', 'timestamp'] 
                                  and df[col].dtype in ['float64', 'int64']]
            
            self.training_metrics = {
                'train_mae': float(train_mae),
                'train_rmse': float(train_rmse),
                'val_mae': float(val_mae),
                'val_rmse': float(val_rmse),
                'order': order,
                'seasonal_order': self.seasonal_order,
                'auto_arima': self.auto_arima,
                'aic': float(self.fitted_model.aic),
                'bic': float(self.fitted_model.bic),
                'n_train_samples': len(train_series),
                'n_val_samples': len(val_series),
                'feature_columns': self.feature_columns
            }
            
            # Save model artifacts
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # Save ARIMA model
            with open(save_path, 'wb') as f:
                pickle.dump({
                    'fitted_model': self.fitted_model,
                    'order': order,
                    'seasonal_order': self.seasonal_order,
                    'feature_columns': self.feature_columns,
                    'model_config': {
                        'order': order,
                        'seasonal_order': self.seasonal_order,
                        'auto_arima': self.auto_arima
                    }
                }, f)
            
            logger.info(f"ARIMA training completed. Train MAE: {train_mae:.4f}, Val MAE: {val_mae:.4f}")
            
            return self.training_metrics
            
        except Exception as e:
            logger.error(f"ARIMA training failed: {str(e)}")
            raise
    
    def predict(self, df: pd.DataFrame, model_path: str) -> pd.DataFrame:
        """
        Make predictions with uncertainty estimation
        
        Args:
            df: Dataframe with features
            model_path: Path to saved model
            
        Returns:
            DataFrame with predictions and uncertainty
        """
        logger.info(f"Making ARIMA predictions with {len(df)} samples")
        
        try:
            # Load model
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.fitted_model = model_data['fitted_model']
            self.feature_columns = model_data['feature_columns']
            
            # Prepare data for prediction
            series = self._prepare_arima_data(df, target_col='dummy')
            
            if len(series) == 0:
                # Handle case where we don't have data
                results = df.copy()
                results['yhat'] = 0.0
                results['sigma'] = 1.0
                results['z'] = 0.0
                results['model_confidence'] = 0.5
                results['cluster_label'] = 'arima_group_d'
                results['top_features'] = 'fallback'
                return results
            
            # Make predictions with confidence intervals
            try:
                # Forecast with confidence intervals
                forecast_result = self.fitted_model.forecast(steps=len(series), alpha=0.2)
                
                if hasattr(forecast_result, 'predicted_mean'):
                    # Newer statsmodels format
                    predictions = forecast_result.predicted_mean.values
                    conf_int = forecast_result.conf_int()
                    if conf_int is not None and len(conf_int) > 0:
                        # Convert confidence intervals to standard deviation approximation
                        uncertainty = (conf_int.iloc[:, 1] - conf_int.iloc[:, 0]).values / (2 * 1.28)
                    else:
                        uncertainty = np.abs(predictions * 0.1)  # 10% of prediction
                else:
                    # Older statsmodels format
                    predictions = forecast_result
                    uncertainty = np.abs(predictions * 0.1)  # 10% of prediction
                    
            except Exception as e:
                logger.warning(f"ARIMA forecasting failed: {e}")
                # Fallback: use last fitted value
                last_fitted = self.fitted_model.fittedvalues.iloc[-1] if len(self.fitted_model.fittedvalues) > 0 else 0
                predictions = np.full(len(series), last_fitted)
                uncertainty = np.full(len(series), abs(last_fitted * 0.1))
            
            # Create results dataframe
            results = df.copy()
            results['yhat'] = predictions
            
            # Ensure uncertainty is positive
            results['sigma'] = np.maximum(uncertainty, 0.01)
            
            # Calculate z-scores
            results['z'] = np.where(results['sigma'] > 0, 
                                  (results.get('amount_btc', 0) - results['yhat']) / results['sigma'], 
                                  0)
            
            # Add explainability features
            results['model_confidence'] = 1.0 / (1.0 + results['sigma'])  # Higher confidence = lower uncertainty
            results['cluster_label'] = 'arima_group_d'
            results['top_features'] = str(self.feature_columns[:5]) if self.feature_columns else 'none'
            
            # Add ARIMA-specific features
            results['residuals'] = results.get('amount_btc', 0) - results['yhat']
            results['arima_order'] = str(self.fitted_model.model.order)
            
            logger.info(f"ARIMA predictions completed. Mean uncertainty: {np.mean(results['sigma']):.4f}")
            
            return results
            
        except Exception as e:
            logger.error(f"ARIMA prediction failed: {str(e)}")
            # Return fallback predictions
            results = df.copy()
            results['yhat'] = 0.0
            results['sigma'] = 1.0
            results['z'] = 0.0
            results['model_confidence'] = 0.5
            results['cluster_label'] = 'arima_group_d'
            results['top_features'] = 'fallback'
            results['residuals'] = 0.0
            results['arima_order'] = '(1,1,1)'
            return results

def main():
    """Example usage and testing"""
    import pandas as pd
    import numpy as np
    
    # Create sample data for testing
    np.random.seed(42)
    n_samples = 500  # Smaller sample for ARIMA
    
    # Create time series data with trend
    dates = pd.date_range('2024-01-01', periods=n_samples, freq='H')
    trend = np.linspace(0, 1, n_samples)
    noise = np.random.normal(0, 0.05, n_samples)
    
    sample_data = pd.DataFrame({
        'address': [f'addr_{i}' for i in range(n_samples)],
        'timestamp': dates,
        'amount_btc': trend + noise,
        'feature_1': np.random.normal(0, 1, n_samples),
        'feature_2': np.random.normal(0, 1, n_samples),
        'feature_3': np.random.normal(0, 1, n_samples),
        'std_btc_30': np.random.exponential(0.05, n_samples)
    })
    
    # Initialize model
    model = ARIMAPredictor(
        order=(1, 1, 1),
        auto_arima=True
    )
    
    # Train model
    metrics = model.train(sample_data, 'models/arima_test.pkl')
    print("Training Metrics:", metrics)
    
    # Make predictions
    predictions = model.predict(sample_data, 'models/arima_test.pkl')
    print("Prediction columns:", predictions.columns.tolist())
    print("Sample predictions:", predictions[['yhat', 'sigma', 'z', 'residuals']].head())

if __name__ == "__main__":
    main()


