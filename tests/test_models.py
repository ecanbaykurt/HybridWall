"""
Unit Tests for ML A/B/C/D/E Experiment Models
Tests each model with small sample data on CPU
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import tempfile
import shutil

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import model classes
from model_lstm import LSTMPredictor
from model_transformer import TransformerPredictor
from model_prophet import ProphetPredictor
from model_arima import ARIMAPredictor
from model_xgboost import XGBoostPredictor

class TestDataGenerator:
    """Generate test data for all models"""
    
    @staticmethod
    def generate_sample_data(n_samples=100, group='A'):
        """Generate sample data for testing"""
        np.random.seed(42 + ord(group) - ord('A'))
        
        if group == 'A':  # LSTM - time series with trend
            dates = pd.date_range('2024-01-01', periods=n_samples, freq='H')
            trend = np.linspace(0, 1, n_samples)
            seasonal = 0.1 * np.sin(2 * np.pi * np.arange(n_samples) / 24)
            noise = np.random.normal(0, 0.05, n_samples)
            amount_btc = trend + seasonal + noise
        elif group == 'B':  # Transformer - complex patterns
            amount_btc = np.random.exponential(0.1, n_samples) * (1 + 0.5 * np.sin(np.arange(n_samples) / 100))
        elif group == 'C':  # Prophet - seasonal patterns
            dates = pd.date_range('2024-01-01', periods=n_samples, freq='D')
            trend = np.linspace(0, 0.5, n_samples)
            weekly = 0.1 * np.sin(2 * np.pi * np.arange(n_samples) / 7)
            yearly = 0.05 * np.sin(2 * np.pi * np.arange(n_samples) / 365)
            amount_btc = trend + weekly + yearly + np.random.normal(0, 0.02, n_samples)
        elif group == 'D':  # ARIMA - autoregressive
            amount_btc = np.random.normal(0.1, 0.05, n_samples)
            for i in range(1, min(10, n_samples)):
                amount_btc[i] += 0.3 * amount_btc[i-1]
        else:  # XGBoost - complex features
            amount_btc = np.random.exponential(0.1, n_samples)
        
        # Ensure positive values
        amount_btc = np.maximum(amount_btc, 0.001)
        
        return pd.DataFrame({
            'address': [f'addr_{group}_{i}' for i in range(n_samples)],
            'amount_btc': amount_btc,
            'feature_1': np.random.normal(0, 1, n_samples),
            'feature_2': np.random.normal(0, 1, n_samples),
            'feature_3': np.random.normal(0, 1, n_samples),
            'feature_4': np.random.uniform(0, 1, n_samples),
            'feature_5': np.random.choice([0, 1], n_samples),
            'std_btc_30': np.random.exponential(0.05, n_samples),
            'timestamp': pd.date_range('2024-01-01', periods=n_samples, freq='H')
        })

class TestLSTMModel:
    """Test LSTM model (Group A)"""
    
    def test_lstm_initialization(self):
        """Test LSTM model initialization"""
        model = LSTMPredictor(sequence_length=5, hidden_size=32, num_layers=1)
        assert model.sequence_length == 5
        assert model.hidden_size == 32
        assert model.num_layers == 1
        assert model.model is None
    
    def test_lstm_training(self):
        """Test LSTM model training"""
        model = LSTMPredictor(sequence_length=5, hidden_size=16, num_layers=1)
        data = TestDataGenerator.generate_sample_data(50, 'A')
        
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'lstm_test.pt')
            
            # Train model
            metrics = model.train(data, model_path, epochs=5, batch_size=16)
            
            # Check training metrics
            assert 'train_mae' in metrics
            assert 'val_mae' in metrics
            assert 'epochs' in metrics
            assert metrics['epochs'] == 5
            assert metrics['train_mae'] >= 0
            assert os.path.exists(model_path)
    
    def test_lstm_prediction(self):
        """Test LSTM model prediction"""
        model = LSTMPredictor(sequence_length=5, hidden_size=16, num_layers=1)
        data = TestDataGenerator.generate_sample_data(50, 'A')
        
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'lstm_test.pt')
            
            # Train model
            model.train(data, model_path, epochs=5, batch_size=16)
            
            # Make predictions
            predictions = model.predict(data, model_path)
            
            # Check prediction structure
            assert len(predictions) == len(data)
            assert 'yhat' in predictions.columns
            assert 'sigma' in predictions.columns
            assert 'z' in predictions.columns
            assert 'model_confidence' in predictions.columns
            assert 'cluster_label' in predictions.columns

class TestTransformerModel:
    """Test Transformer model (Group B)"""
    
    def test_transformer_initialization(self):
        """Test Transformer model initialization"""
        model = TransformerPredictor(sequence_length=5, d_model=32, nhead=2, num_layers=1)
        assert model.sequence_length == 5
        assert model.d_model == 32
        assert model.nhead == 2
        assert model.num_layers == 1
    
    def test_transformer_training(self):
        """Test Transformer model training"""
        model = TransformerPredictor(sequence_length=5, d_model=16, nhead=2, num_layers=1)
        data = TestDataGenerator.generate_sample_data(50, 'B')
        
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'transformer_test.pt')
            
            # Train model
            metrics = model.train(data, model_path, epochs=5, batch_size=16)
            
            # Check training metrics
            assert 'train_mae' in metrics
            assert 'val_mae' in metrics
            assert metrics['train_mae'] >= 0
            assert os.path.exists(model_path)
    
    def test_transformer_prediction(self):
        """Test Transformer model prediction"""
        model = TransformerPredictor(sequence_length=5, d_model=16, nhead=2, num_layers=1)
        data = TestDataGenerator.generate_sample_data(50, 'B')
        
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'transformer_test.pt')
            
            # Train model
            model.train(data, model_path, epochs=5, batch_size=16)
            
            # Make predictions
            predictions = model.predict(data, model_path)
            
            # Check prediction structure
            assert len(predictions) == len(data)
            assert 'yhat' in predictions.columns
            assert 'sigma' in predictions.columns
            assert 'z' in predictions.columns

class TestProphetModel:
    """Test Prophet model (Group C)"""
    
    def test_prophet_initialization(self):
        """Test Prophet model initialization"""
        model = ProphetPredictor(
            seasonality_mode='additive',
            changepoint_prior_scale=0.05,
            daily_seasonality=False,
            weekly_seasonality=True
        )
        assert model.seasonality_mode == 'additive'
        assert model.changepoint_prior_scale == 0.05
        assert model.daily_seasonality == False
        assert model.weekly_seasonality == True
    
    def test_prophet_training(self):
        """Test Prophet model training"""
        model = ProphetPredictor(
            seasonality_mode='additive',
            daily_seasonality=False,
            weekly_seasonality=False,
            yearly_seasonality=False
        )
        data = TestDataGenerator.generate_sample_data(50, 'C')
        
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'prophet_test.pkl')
            
            # Train model
            metrics = model.train(data, model_path)
            
            # Check training metrics
            assert 'train_mae' in metrics
            assert 'val_mae' in metrics
            assert metrics['train_mae'] >= 0
            assert os.path.exists(model_path)
    
    def test_prophet_prediction(self):
        """Test Prophet model prediction"""
        model = ProphetPredictor(
            seasonality_mode='additive',
            daily_seasonality=False,
            weekly_seasonality=False,
            yearly_seasonality=False
        )
        data = TestDataGenerator.generate_sample_data(50, 'C')
        
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'prophet_test.pkl')
            
            # Train model
            model.train(data, model_path)
            
            # Make predictions
            predictions = model.predict(data, model_path)
            
            # Check prediction structure
            assert len(predictions) == len(data)
            assert 'yhat' in predictions.columns
            assert 'sigma' in predictions.columns
            assert 'z' in predictions.columns

class TestARIMAModel:
    """Test ARIMA model (Group D)"""
    
    def test_arima_initialization(self):
        """Test ARIMA model initialization"""
        model = ARIMAPredictor(order=(1, 1, 1), auto_arima=True)
        assert model.order == (1, 1, 1)
        assert model.auto_arima == True
    
    def test_arima_training(self):
        """Test ARIMA model training"""
        model = ARIMAPredictor(order=(1, 1, 1), auto_arima=True)
        data = TestDataGenerator.generate_sample_data(50, 'D')
        
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'arima_test.pkl')
            
            # Train model
            metrics = model.train(data, model_path)
            
            # Check training metrics
            assert 'train_mae' in metrics
            assert 'val_mae' in metrics
            assert metrics['train_mae'] >= 0
            assert os.path.exists(model_path)
    
    def test_arima_prediction(self):
        """Test ARIMA model prediction"""
        model = ARIMAPredictor(order=(1, 1, 1), auto_arima=True)
        data = TestDataGenerator.generate_sample_data(50, 'D')
        
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'arima_test.pkl')
            
            # Train model
            model.train(data, model_path)
            
            # Make predictions
            predictions = model.predict(data, model_path)
            
            # Check prediction structure
            assert len(predictions) == len(data)
            assert 'yhat' in predictions.columns
            assert 'sigma' in predictions.columns
            assert 'z' in predictions.columns

class TestXGBoostModel:
    """Test XGBoost model (Group E)"""
    
    def test_xgboost_initialization(self):
        """Test XGBoost model initialization"""
        model = XGBoostPredictor(
            n_estimators=10,
            max_depth=3,
            learning_rate=0.1,
            lag_features=True,
            rolling_features=True
        )
        assert model.n_estimators == 10
        assert model.max_depth == 3
        assert model.lag_features == True
        assert model.rolling_features == True
    
    def test_xgboost_training(self):
        """Test XGBoost model training"""
        model = XGBoostPredictor(
            n_estimators=10,
            max_depth=3,
            lag_features=False,  # Disable for faster testing
            rolling_features=False
        )
        data = TestDataGenerator.generate_sample_data(50, 'E')
        
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'xgboost_test.pkl')
            
            # Train model
            metrics = model.train(data, model_path)
            
            # Check training metrics
            assert 'train_mae' in metrics
            assert 'val_mae' in metrics
            assert metrics['train_mae'] >= 0
            assert os.path.exists(model_path)
    
    def test_xgboost_prediction(self):
        """Test XGBoost model prediction"""
        model = XGBoostPredictor(
            n_estimators=10,
            max_depth=3,
            lag_features=False,
            rolling_features=False
        )
        data = TestDataGenerator.generate_sample_data(50, 'E')
        
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'xgboost_test.pkl')
            
            # Train model
            model.train(data, model_path)
            
            # Make predictions
            predictions = model.predict(data, model_path)
            
            # Check prediction structure
            assert len(predictions) == len(data)
            assert 'yhat' in predictions.columns
            assert 'sigma' in predictions.columns
            assert 'z' in predictions.columns

class TestModelIntegration:
    """Integration tests for all models"""
    
    def test_all_models_with_same_data(self):
        """Test all models with the same dataset"""
        data = TestDataGenerator.generate_sample_data(100, 'A')
        
        models = {
            'LSTM': LSTMPredictor(sequence_length=5, hidden_size=16, num_layers=1),
            'Transformer': TransformerPredictor(sequence_length=5, d_model=16, nhead=2, num_layers=1),
            'Prophet': ProphetPredictor(daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False),
            'ARIMA': ARIMAPredictor(order=(1, 1, 1), auto_arima=True),
            'XGBoost': XGBoostPredictor(n_estimators=5, max_depth=3, lag_features=False, rolling_features=False)
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            results = {}
            
            for name, model in models.items():
                model_path = os.path.join(temp_dir, f'{name.lower()}_test.pt')
                if name in ['Prophet', 'ARIMA', 'XGBoost']:
                    model_path = model_path.replace('.pt', '.pkl')
                
                # Train model
                metrics = model.train(data, model_path, epochs=3)
                results[name] = {
                    'training_mae': metrics.get('train_mae', 0),
                    'model_exists': os.path.exists(model_path)
                }
            
            # Check all models trained successfully
            for name, result in results.items():
                assert result['model_exists'], f"{name} model file not created"
                assert result['training_mae'] >= 0, f"{name} training MAE is negative"
    
    def test_model_prediction_consistency(self):
        """Test that all models produce consistent prediction structures"""
        data = TestDataGenerator.generate_sample_data(50, 'A')
        
        models = {
            'LSTM': LSTMPredictor(sequence_length=5, hidden_size=16, num_layers=1),
            'XGBoost': XGBoostPredictor(n_estimators=5, max_depth=3, lag_features=False, rolling_features=False)
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            predictions = {}
            
            for name, model in models.items():
                model_path = os.path.join(temp_dir, f'{name.lower()}_test.pt')
                if name == 'XGBoost':
                    model_path = model_path.replace('.pt', '.pkl')
                
                # Train and predict
                model.train(data, model_path, epochs=3)
                pred = model.predict(data, model_path)
                predictions[name] = pred
            
            # Check all predictions have required columns
            required_columns = ['yhat', 'sigma', 'z', 'model_confidence', 'cluster_label']
            
            for name, pred in predictions.items():
                for col in required_columns:
                    assert col in pred.columns, f"{name} missing column: {col}"
                assert len(pred) == len(data), f"{name} prediction length mismatch"

# Test configuration
@pytest.fixture(scope="session")
def test_config():
    """Test configuration"""
    return {
        'n_samples': 50,
        'epochs': 5,
        'batch_size': 16,
        'test_groups': ['A', 'B', 'C', 'D', 'E']
    }

# Run tests
if __name__ == "__main__":
    # Run specific test
    pytest.main([__file__, "-v", "--tb=short"])







