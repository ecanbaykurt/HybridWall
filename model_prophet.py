"""
Prophet Model for Group C (1.25% of dataset)
Forecasting model using Facebook Prophet with uncertainty estimation
"""

import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProphetPredictor:
    """Prophet Model wrapper with train/predict interface"""
    
    def __init__(self, seasonality_mode='multiplicative', changepoint_prior_scale=0.05,
                 seasonality_prior_scale=10.0, holidays_prior_scale=10.0,
                 daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True):
        self.seasonality_mode = seasonality_mode
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.holidays_prior_scale = holidays_prior_scale
        self.daily_seasonality = daily_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.yearly_seasonality = yearly_seasonality
        
        self.model = None
        self.feature_columns = None
        self.training_metrics = {}
        
    def _prepare_prophet_data(self, df: pd.DataFrame, target_col='amount_btc') -> pd.DataFrame:
        """Prepare data for Prophet training"""
        # Prophet expects 'ds' (datetime) and 'y' (target) columns
        prophet_data = []
        
        for idx, row in df.iterrows():
            # Create synthetic datetime if not present
            if 'timestamp' in df.columns:
                ds = pd.to_datetime(row['timestamp'])
            else:
                # Create synthetic datetime based on index
                ds = pd.Timestamp('2024-01-01') + pd.Timedelta(days=idx)
            
            # Use target value
            y = row[target_col] if target_col in df.columns else 0.0
            
            # Add additional regressors (features)
            record = {'ds': ds, 'y': y}
            
            # Add numeric features as regressors
            if self.feature_columns is None:
                self.feature_columns = [col for col in df.columns 
                                      if col not in ['address', target_col, 'timestamp'] 
                                      and df[col].dtype in ['float64', 'int64']]
            
            for feature in self.feature_columns:
                if feature in df.columns:
                    record[feature] = row[feature]
            
            prophet_data.append(record)
        
        return pd.DataFrame(prophet_data)
    
    def train(self, df: pd.DataFrame, save_path: str, **kwargs) -> Dict:
        """
        Train Prophet model
        
        Args:
            df: Training dataframe with features and target
            save_path: Path to save model artifacts
            **kwargs: Additional Prophet parameters
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Starting Prophet training with {len(df)} samples")
        
        try:
            # Prepare data for Prophet
            prophet_data = self._prepare_prophet_data(df)
            
            if len(prophet_data) == 0:
                raise ValueError("No data prepared for Prophet")
            
            # Initialize Prophet model
            self.model = Prophet(
                seasonality_mode=self.seasonality_mode,
                changepoint_prior_scale=self.changepoint_prior_scale,
                seasonality_prior_scale=self.seasonality_prior_scale,
                holidays_prior_scale=self.holidays_prior_scale,
                daily_seasonality=self.daily_seasonality,
                weekly_seasonality=self.weekly_seasonality,
                yearly_seasonality=self.yearly_seasonality,
                **kwargs
            )
            
            # Add regressors for additional features
            if self.feature_columns:
                for feature in self.feature_columns[:5]:  # Limit to top 5 features
                    try:
                        self.model.add_regressor(feature)
                    except Exception as e:
                        logger.warning(f"Could not add regressor {feature}: {e}")
            
            # Split data for validation (last 20% for validation)
            split_idx = int(len(prophet_data) * 0.8)
            train_data = prophet_data[:split_idx]
            val_data = prophet_data[split_idx:]
            
            # Fit the model
            self.model.fit(train_data)
            
            # Make predictions on training set
            train_forecast = self.model.predict(train_data[['ds'] + [col for col in train_data.columns 
                                                                     if col not in ['ds', 'y']]])
            
            # Calculate training metrics
            train_mae = mean_absolute_error(train_data['y'], train_forecast['yhat'])
            train_rmse = np.sqrt(mean_squared_error(train_data['y'], train_forecast['yhat']))
            
            # Calculate validation metrics if we have validation data
            if len(val_data) > 0:
                val_forecast = self.model.predict(val_data[['ds'] + [col for col in val_data.columns 
                                                                     if col not in ['ds', 'y']]])
                val_mae = mean_absolute_error(val_data['y'], val_forecast['yhat'])
                val_rmse = np.sqrt(mean_squared_error(val_data['y'], val_forecast['yhat']))
            else:
                val_mae = train_mae
                val_rmse = train_rmse
            
            self.training_metrics = {
                'train_mae': float(train_mae),
                'train_rmse': float(train_rmse),
                'val_mae': float(val_mae),
                'val_rmse': float(val_rmse),
                'seasonality_mode': self.seasonality_mode,
                'changepoint_prior_scale': self.changepoint_prior_scale,
                'seasonality_prior_scale': self.seasonality_prior_scale,
                'daily_seasonality': self.daily_seasonality,
                'weekly_seasonality': self.weekly_seasonality,
                'yearly_seasonality': self.yearly_seasonality,
                'feature_columns': self.feature_columns,
                'n_train_samples': len(train_data),
                'n_val_samples': len(val_data)
            }
            
            # Save model artifacts
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # Save Prophet model
            with open(save_path, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'feature_columns': self.feature_columns,
                    'model_config': {
                        'seasonality_mode': self.seasonality_mode,
                        'changepoint_prior_scale': self.changepoint_prior_scale,
                        'seasonality_prior_scale': self.seasonality_prior_scale,
                        'holidays_prior_scale': self.holidays_prior_scale,
                        'daily_seasonality': self.daily_seasonality,
                        'weekly_seasonality': self.weekly_seasonality,
                        'yearly_seasonality': self.yearly_seasonality
                    }
                }, f)
            
            logger.info(f"Prophet training completed. Train MAE: {train_mae:.4f}, Val MAE: {val_mae:.4f}")
            
            return self.training_metrics
            
        except Exception as e:
            logger.error(f"Prophet training failed: {str(e)}")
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
        logger.info(f"Making Prophet predictions with {len(df)} samples")
        
        try:
            # Load model
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.feature_columns = model_data['feature_columns']
            
            # Prepare data for prediction
            prophet_data = self._prepare_prophet_data(df, target_col='dummy')  # No target needed
            
            if len(prophet_data) == 0:
                # Handle case where we don't have data
                results = df.copy()
                results['yhat'] = 0.0
                results['sigma'] = 1.0
                results['z'] = 0.0
                results['model_confidence'] = 0.5
                results['cluster_label'] = 'prophet_group_c'
                results['top_features'] = 'fallback'
                return results
            
            # Make predictions
            forecast = self.model.predict(prophet_data[['ds'] + [col for col in prophet_data.columns 
                                                                 if col not in ['ds', 'y']]])
            
            # Create results dataframe
            results = df.copy()
            results['yhat'] = forecast['yhat'].values
            
            # Use Prophet's uncertainty intervals as sigma
            # Prophet provides yhat_lower and yhat_upper for uncertainty
            if 'yhat_lower' in forecast.columns and 'yhat_upper' in forecast.columns:
                # Convert confidence intervals to standard deviation approximation
                # Assuming 80% confidence interval, sigma ≈ (upper - lower) / (2 * 1.28)
                results['sigma'] = (forecast['yhat_upper'] - forecast['yhat_lower']).values / (2 * 1.28)
            else:
                # Fallback uncertainty
                results['sigma'] = np.abs(forecast['yhat'] * 0.1).values  # 10% of prediction
            
            # Calculate z-scores
            results['z'] = np.where(results['sigma'] > 0, 
                                  (results.get('amount_btc', 0) - results['yhat']) / results['sigma'], 
                                  0)
            
            # Add explainability features
            results['model_confidence'] = 1.0 / (1.0 + results['sigma'])  # Higher confidence = lower uncertainty
            results['cluster_label'] = 'prophet_group_c'
            results['top_features'] = str(self.feature_columns[:5]) if self.feature_columns else 'none'
            
            # Add Prophet-specific features
            results['trend'] = forecast['trend'].values if 'trend' in forecast.columns else 0
            results['seasonal'] = forecast['seasonal'].values if 'seasonal' in forecast.columns else 0
            
            logger.info(f"Prophet predictions completed. Mean uncertainty: {np.mean(results['sigma']):.4f}")
            
            return results
            
        except Exception as e:
            logger.error(f"Prophet prediction failed: {str(e)}")
            # Return fallback predictions
            results = df.copy()
            results['yhat'] = 0.0
            results['sigma'] = 1.0
            results['z'] = 0.0
            results['model_confidence'] = 0.5
            results['cluster_label'] = 'prophet_group_c'
            results['top_features'] = 'fallback'
            results['trend'] = 0.0
            results['seasonal'] = 0.0
            return results

def main():
    """Example usage and testing"""
    import pandas as pd
    import numpy as np
    
    # Create sample data for testing
    np.random.seed(42)
    n_samples = 1000
    
    # Create time series data with trend and seasonality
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
        'std_btc_30': np.random.exponential(0.05, n_samples)
    })
    
    # Initialize model
    model = ProphetPredictor(
        seasonality_mode='additive',
        changepoint_prior_scale=0.05,
        daily_seasonality=True,
        weekly_seasonality=False,
        yearly_seasonality=False
    )
    
    # Train model
    metrics = model.train(sample_data, 'models/prophet_test.pkl')
    print("Training Metrics:", metrics)
    
    # Make predictions
    predictions = model.predict(sample_data, 'models/prophet_test.pkl')
    print("Prediction columns:", predictions.columns.tolist())
    print("Sample predictions:", predictions[['yhat', 'sigma', 'z', 'trend', 'seasonal']].head())

if __name__ == "__main__":
    main()


