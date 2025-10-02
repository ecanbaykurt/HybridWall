"""
A/B/C/D/E Experiment Orchestrator
Executes all model groups sequentially with error handling and cost optimization
"""

import os
import sys
import json
import time
import logging
import traceback
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

# Import model classes
from model_lstm import LSTMPredictor
from model_transformer import TransformerPredictor
from model_prophet import ProphetPredictor
from model_arima import ARIMAPredictor
from model_xgboost import XGBoostPredictor

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('abtest.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class ABTestOrchestrator:
    """Orchestrator for running A/B/C/D/E experiments"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.results = {}
        self.start_time = datetime.now()
        
        # Model configurations
        self.model_configs = {
            'A': {
                'name': 'LSTM',
                'class': LSTMPredictor,
                'sample_percent': 1.00,
                'seed': 'seed_a_2024',
                'params': {
                    'sequence_length': 10,
                    'hidden_size': 64,
                    'num_layers': 2,
                    'dropout': 0.2
                }
            },
            'B': {
                'name': 'Transformer',
                'class': TransformerPredictor,
                'sample_percent': 1.25,
                'seed': 'seed_b_2024',
                'params': {
                    'sequence_length': 10,
                    'd_model': 64,
                    'nhead': 4,
                    'num_layers': 2,
                    'dropout': 0.1
                }
            },
            'C': {
                'name': 'Prophet',
                'class': ProphetPredictor,
                'sample_percent': 1.25,
                'seed': 'seed_c_2024',
                'params': {
                    'seasonality_mode': 'multiplicative',
                    'changepoint_prior_scale': 0.05,
                    'seasonality_prior_scale': 10.0,
                    'daily_seasonality': False,
                    'weekly_seasonality': True,
                    'yearly_seasonality': True
                }
            },
            'D': {
                'name': 'ARIMA',
                'class': ARIMAPredictor,
                'sample_percent': 1.25,
                'seed': 'seed_d_2024',
                'params': {
                    'order': (1, 1, 1),
                    'seasonal_order': (0, 0, 0, 0),
                    'auto_arima': True
                }
            },
            'E': {
                'name': 'XGBoost',
                'class': XGBoostPredictor,
                'sample_percent': 1.25,
                'seed': 'seed_e_2024',
                'params': {
                    'n_estimators': 100,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'lag_features': True,
                    'rolling_features': True,
                    'max_lag': 5,
                    'rolling_windows': [3, 7, 14]
                }
            }
        }
        
        # Set random seed for reproducibility
        if 'ABTEST_SEED' in os.environ:
            np.random.seed(int(os.environ['ABTEST_SEED']))
            logger.info(f"Set random seed to {os.environ['ABTEST_SEED']}")
    
    def load_sample_data(self, group: str) -> pd.DataFrame:
        """Load sample data for a specific group"""
        try:
            # Check if we have BigQuery access
            if self.config.get('use_bigquery', True):
                return self._load_from_bigquery(group)
            else:
                return self._load_from_local_csv(group)
        except Exception as e:
            logger.warning(f"Could not load data for group {group}: {e}")
            return self._generate_fallback_data(group)
    
    def _load_from_bigquery(self, group: str) -> pd.DataFrame:
        """Load data from BigQuery"""
        try:
            from google.cloud import bigquery
            
            client = bigquery.Client()
            project_id = self.config.get('PROJECT_ID')
            dataset = self.config.get('BQ_DATASET')
            
            query = f"""
            SELECT *
            FROM `{project_id}.{dataset}.group_{group.lower()}_sample`
            LIMIT {self.config.get('SAMPLE_LIMIT_PER_GROUP', 2000)}
            """
            
            logger.info(f"Loading data for group {group} from BigQuery")
            df = client.query(query).to_dataframe()
            
            if len(df) == 0:
                raise ValueError(f"No data found for group {group}")
            
            logger.info(f"Loaded {len(df)} samples for group {group}")
            return df
            
        except ImportError:
            logger.warning("BigQuery client not available, falling back to local data")
            return self._load_from_local_csv(group)
        except Exception as e:
            logger.error(f"BigQuery loading failed for group {group}: {e}")
            return self._load_from_local_csv(group)
    
    def _load_from_local_csv(self, group: str) -> pd.DataFrame:
        """Load data from local CSV files"""
        csv_path = f"data/sample/group_{group.lower()}_sample.csv"
        
        if os.path.exists(csv_path):
            logger.info(f"Loading data for group {group} from local CSV")
            df = pd.read_csv(csv_path)
            # Limit samples if configured
            limit = self.config.get('SAMPLE_LIMIT_PER_GROUP', 2000)
            if len(df) > limit:
                df = df.sample(n=limit, random_state=42)
            logger.info(f"Loaded {len(df)} samples for group {group}")
            return df
        else:
            logger.warning(f"Local CSV not found for group {group}: {csv_path}")
            return self._generate_fallback_data(group)
    
    def _generate_fallback_data(self, group: str) -> pd.DataFrame:
        """Generate fallback synthetic data"""
        logger.info(f"Generating fallback data for group {group}")
        
        n_samples = self.config.get('SAMPLE_LIMIT_PER_GROUP', 2000)
        
        # Generate synthetic data with different patterns per group
        np.random.seed(42 + ord(group) - ord('A'))  # Different seed per group
        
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
        
        # Create feature dataframe
        df = pd.DataFrame({
            'address': [f'addr_{group}_{i}' for i in range(n_samples)],
            'amount_btc': np.maximum(amount_btc, 0.001),  # Ensure positive values
            'feature_1': np.random.normal(0, 1, n_samples),
            'feature_2': np.random.normal(0, 1, n_samples),
            'feature_3': np.random.normal(0, 1, n_samples),
            'feature_4': np.random.uniform(0, 1, n_samples),
            'feature_5': np.random.choice([0, 1], n_samples),
            'std_btc_30': np.random.exponential(0.05, n_samples),
            'timestamp': pd.date_range('2024-01-01', periods=n_samples, freq='H')
        })
        
        logger.info(f"Generated {len(df)} fallback samples for group {group}")
        return df
    
    def train_model(self, group: str, df: pd.DataFrame) -> Dict:
        """Train model for a specific group"""
        logger.info(f"Starting training for group {group}")
        
        try:
            config = self.model_configs[group]
            model_class = config['class']
            params = config['params']
            
            # Initialize model
            model = model_class(**params)
            
            # Prepare save path
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            model_save_path = f"models/{group.lower()}/model_{timestamp}.pt"
            if group == 'C':  # Prophet uses .pkl
                model_save_path = model_save_path.replace('.pt', '.pkl')
            elif group == 'D':  # ARIMA uses .pkl
                model_save_path = model_save_path.replace('.pt', '.pkl')
            elif group == 'E':  # XGBoost uses .pkl
                model_save_path = model_save_path.replace('.pt', '.pkl')
            
            # Train model
            training_metrics = model.train(df, model_save_path)
            
            # Add metadata
            training_metrics.update({
                'group': group,
                'model_name': config['name'],
                'sample_size': len(df),
                'sample_percent': config['sample_percent'],
                'seed': config['seed'],
                'model_save_path': model_save_path,
                'training_time': time.time()
            })
            
            logger.info(f"Training completed for group {group}")
            return training_metrics
            
        except Exception as e:
            logger.error(f"Training failed for group {group}: {str(e)}")
            logger.error(traceback.format_exc())
            return {
                'group': group,
                'model_name': config['name'],
                'error': str(e),
                'training_time': time.time()
            }
    
    def evaluate_model(self, group: str, df: pd.DataFrame, model_path: str) -> Dict:
        """Evaluate model on validation data"""
        logger.info(f"Starting evaluation for group {group}")
        
        try:
            config = self.model_configs[group]
            model_class = config['class']
            params = config['params']
            
            # Initialize model
            model = model_class(**params)
            
            # Make predictions
            predictions = model.predict(df, model_path)
            
            # Calculate metrics
            if 'amount_btc' in df.columns and 'yhat' in predictions.columns:
                actual = df['amount_btc'].values
                predicted = predictions['yhat'].values
                sigma = predictions['sigma'].values
                
                # Regression metrics
                mae = np.mean(np.abs(actual - predicted))
                rmse = np.sqrt(np.mean((actual - predicted) ** 2))
                
                # Classification metrics (threshold-based)
                threshold = np.percentile(actual, 75)  # Top 25% as "high risk"
                actual_binary = (actual > threshold).astype(int)
                predicted_binary = (predicted > threshold).astype(int)
                
                # Calculate classification metrics
                tp = np.sum((actual_binary == 1) & (predicted_binary == 1))
                fp = np.sum((actual_binary == 0) & (predicted_binary == 1))
                fn = np.sum((actual_binary == 1) & (predicted_binary == 0))
                tn = np.sum((actual_binary == 0) & (predicted_binary == 0))
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                
                # Calibration metrics
                z_scores = (actual - predicted) / np.maximum(sigma, 1e-6)
                calibration_error = np.mean(np.abs(z_scores))
                
            else:
                mae = rmse = precision = recall = f1 = fpr = calibration_error = 0
            
            evaluation_metrics = {
                'group': group,
                'mae': float(mae),
                'rmse': float(rmse),
                'precision': float(precision),
                'recall': float(recall),
                'f1': float(f1),
                'false_positive_rate': float(fpr),
                'calibration_error': float(calibration_error),
                'n_samples': len(df),
                'evaluation_time': time.time()
            }
            
            # Save predictions
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            predictions_path = f"results/{group.lower()}/predictions_{timestamp}.parquet"
            os.makedirs(os.path.dirname(predictions_path), exist_ok=True)
            predictions.to_parquet(predictions_path)
            
            logger.info(f"Evaluation completed for group {group}")
            return evaluation_metrics
            
        except Exception as e:
            logger.error(f"Evaluation failed for group {group}: {str(e)}")
            logger.error(traceback.format_exc())
            return {
                'group': group,
                'error': str(e),
                'evaluation_time': time.time()
            }
    
    def run_experiment(self) -> Dict:
        """Run the complete A/B/C/D/E experiment"""
        logger.info("Starting A/B/C/D/E experiment")
        
        all_results = {
            'experiment_start_time': self.start_time.isoformat(),
            'config': self.config,
            'groups': {}
        }
        
        # Run each group sequentially (can be parallelized if resources allow)
        for group in ['A', 'B', 'C', 'D', 'E']:
            logger.info(f"Processing group {group}")
            
            try:
                # Load data
                df = self.load_sample_data(group)
                
                # Train model
                training_results = self.train_model(group, df)
                all_results['groups'][group] = {'training': training_results}
                
                # Evaluate model if training was successful
                if 'error' not in training_results:
                    model_path = training_results.get('model_save_path')
                    if model_path and os.path.exists(model_path):
                        evaluation_results = self.evaluate_model(group, df, model_path)
                        all_results['groups'][group]['evaluation'] = evaluation_results
                    else:
                        logger.warning(f"Model file not found for group {group}: {model_path}")
                        all_results['groups'][group]['evaluation'] = {'error': 'Model file not found'}
                else:
                    logger.error(f"Skipping evaluation for group {group} due to training error")
                
            except Exception as e:
                logger.error(f"Failed to process group {group}: {str(e)}")
                all_results['groups'][group] = {
                    'training': {'error': str(e)},
                    'evaluation': {'error': 'Training failed'}
                }
        
        # Add summary statistics
        all_results['experiment_end_time'] = datetime.now().isoformat()
        all_results['total_duration'] = (datetime.now() - self.start_time).total_seconds()
        
        # Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_path = f"results/summary_{timestamp}.json"
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        logger.info(f"Experiment completed. Results saved to {results_path}")
        return all_results

def load_config() -> Dict:
    """Load configuration from environment variables"""
    config = {
        'PROJECT_ID': os.environ.get('PROJECT_ID', 'your-project-id'),
        'BQ_DATASET': os.environ.get('BQ_DATASET', 'your_dataset'),
        'FEATURE_TABLE': os.environ.get('FEATURE_TABLE', 'your_table'),
        'GCS_BUCKET': os.environ.get('GCS_BUCKET', 'your-bucket'),
        'SAMPLE_LIMIT_PER_GROUP': int(os.environ.get('SAMPLE_LIMIT_PER_GROUP', '2000')),
        'use_bigquery': os.environ.get('USE_BIGQUERY', 'true').lower() == 'true',
        'FULL_TRAIN': os.environ.get('FULL_TRAIN', 'false').lower() == 'true',
        'BUDGET_DOLLARS': float(os.environ.get('BUDGET_DOLLARS', '10.0')),
        'PREEMPTIBLE': os.environ.get('PREEMPTIBLE', 'true').lower() == 'true'
    }
    
    # Adjust sample limit based on budget
    if config['BUDGET_DOLLARS'] < 5:
        config['SAMPLE_LIMIT_PER_GROUP'] = min(config['SAMPLE_LIMIT_PER_GROUP'], 500)
    elif config['BUDGET_DOLLARS'] < 10:
        config['SAMPLE_LIMIT_PER_GROUP'] = min(config['SAMPLE_LIMIT_PER_GROUP'], 1000)
    
    return config

def main():
    """Main entry point"""
    try:
        # Load configuration
        config = load_config()
        logger.info(f"Configuration: {config}")
        
        # Create orchestrator
        orchestrator = ABTestOrchestrator(config)
        
        # Run experiment
        results = orchestrator.run_experiment()
        
        # Print summary
        print("\n" + "="*50)
        print("A/B/C/D/E EXPERIMENT SUMMARY")
        print("="*50)
        
        for group, group_results in results['groups'].items():
            print(f"\nGroup {group}:")
            
            if 'training' in group_results:
                training = group_results['training']
                if 'error' in training:
                    print(f"  Training: ERROR - {training['error']}")
                else:
                    print(f"  Training: SUCCESS - MAE: {training.get('train_mae', 'N/A'):.4f}")
            
            if 'evaluation' in group_results:
                evaluation = group_results['evaluation']
                if 'error' in evaluation:
                    print(f"  Evaluation: ERROR - {evaluation['error']}")
                else:
                    print(f"  Evaluation: SUCCESS - MAE: {evaluation.get('mae', 'N/A'):.4f}, F1: {evaluation.get('f1', 'N/A'):.4f}")
        
        print(f"\nTotal Duration: {results['total_duration']:.2f} seconds")
        print(f"Results saved to: results/summary_*.json")
        
    except Exception as e:
        logger.error(f"Experiment failed: {str(e)}")
        logger.error(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()


