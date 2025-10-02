"""
LSTM Model for Group A (1.00% of dataset)
Forecasting model using LSTM neural network with uncertainty estimation
"""

import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LSTMDataset(Dataset):
    """PyTorch Dataset for LSTM training"""
    
    def __init__(self, sequences, targets):
        self.sequences = sequences
        self.targets = targets
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.sequences[idx]), torch.FloatTensor([self.targets[idx]])

class LSTMModel(nn.Module):
    """LSTM Neural Network for time series forecasting"""
    
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Take the last output
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        
        return out

class LSTMPredictor:
    """LSTM Model wrapper with train/predict interface"""
    
    def __init__(self, sequence_length=10, hidden_size=64, num_layers=2, dropout=0.2):
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.training_metrics = {}
        
    def _prepare_sequences(self, df: pd.DataFrame, target_col='amount_btc') -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for LSTM training"""
        if self.feature_columns is None:
            # Select numeric features (exclude target and address)
            self.feature_columns = [col for col in df.columns 
                                  if col not in ['address', target_col] and df[col].dtype in ['float64', 'int64']]
        
        # Fill missing values
        df_features = df[self.feature_columns].fillna(0)
        
        # Scale features
        scaled_features = self.scaler.fit_transform(df_features)
        
        sequences = []
        targets = []
        
        for i in range(self.sequence_length, len(scaled_features)):
            seq = scaled_features[i-self.sequence_length:i]
            target = df.iloc[i][target_col] if target_col in df.columns else 0
            
            sequences.append(seq)
            targets.append(target)
        
        return np.array(sequences), np.array(targets)
    
    def _create_model(self, input_size: int) -> LSTMModel:
        """Create LSTM model with specified input size"""
        return LSTMModel(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        )
    
    def train(self, df: pd.DataFrame, save_path: str, epochs: int = 50, batch_size: int = 32, 
              validation_split: float = 0.2) -> Dict:
        """
        Train LSTM model
        
        Args:
            df: Training dataframe with features and target
            save_path: Path to save model artifacts
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of data to use for validation
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Starting LSTM training with {len(df)} samples")
        
        try:
            # Prepare sequences
            sequences, targets = self._prepare_sequences(df)
            
            if len(sequences) == 0:
                raise ValueError("No sequences created from data")
            
            # Split data
            split_idx = int(len(sequences) * (1 - validation_split))
            X_train, X_val = sequences[:split_idx], sequences[split_idx:]
            y_train, y_val = targets[:split_idx], targets[split_idx:]
            
            # Create datasets and dataloaders
            train_dataset = LSTMDataset(X_train, y_train)
            val_dataset = LSTMDataset(X_val, y_val)
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            
            # Create model
            input_size = sequences.shape[2]
            self.model = self._create_model(input_size)
            
            # Training setup
            criterion = nn.MSELoss()
            optimizer = optim.Adam(self.model.parameters(), lr=0.001)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
            
            # Training loop
            train_losses = []
            val_losses = []
            
            for epoch in range(epochs):
                # Training
                self.model.train()
                train_loss = 0.0
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()
                
                # Validation
                self.model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        outputs = self.model(batch_X)
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item()
                
                train_loss /= len(train_loader)
                val_loss /= len(val_loader)
                
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                
                scheduler.step(val_loss)
                
                if epoch % 10 == 0:
                    logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Calculate final metrics
            self.model.eval()
            with torch.no_grad():
                train_preds = []
                train_targets = []
                for batch_X, batch_y in train_loader:
                    outputs = self.model(batch_X)
                    train_preds.extend(outputs.numpy().flatten())
                    train_targets.extend(batch_y.numpy().flatten())
                
                val_preds = []
                val_targets = []
                for batch_X, batch_y in val_loader:
                    outputs = self.model(batch_X)
                    val_preds.extend(outputs.numpy().flatten())
                    val_targets.extend(batch_y.numpy().flatten())
            
            # Calculate metrics
            train_mae = mean_absolute_error(train_targets, train_preds)
            train_rmse = np.sqrt(mean_squared_error(train_targets, train_preds))
            val_mae = mean_absolute_error(val_targets, val_preds)
            val_rmse = np.sqrt(mean_squared_error(val_targets, val_preds))
            
            self.training_metrics = {
                'train_mae': float(train_mae),
                'train_rmse': float(train_rmse),
                'val_mae': float(val_mae),
                'val_rmse': float(val_rmse),
                'final_train_loss': float(train_losses[-1]),
                'final_val_loss': float(val_losses[-1]),
                'epochs': epochs,
                'batch_size': batch_size,
                'sequence_length': self.sequence_length,
                'hidden_size': self.hidden_size,
                'num_layers': self.num_layers,
                'dropout': self.dropout,
                'train_losses': train_losses,
                'val_losses': val_losses
            }
            
            # Save model artifacts
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # Save PyTorch model
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'model_config': {
                    'input_size': input_size,
                    'hidden_size': self.hidden_size,
                    'num_layers': self.num_layers,
                    'dropout': self.dropout,
                    'sequence_length': self.sequence_length
                }
            }, save_path)
            
            logger.info(f"LSTM training completed. Train MAE: {train_mae:.4f}, Val MAE: {val_mae:.4f}")
            
            return self.training_metrics
            
        except Exception as e:
            logger.error(f"LSTM training failed: {str(e)}")
            raise
    
    def predict(self, df: pd.DataFrame, model_path: str, mc_dropout_samples: int = 100) -> pd.DataFrame:
        """
        Make predictions with uncertainty estimation
        
        Args:
            df: Dataframe with features
            model_path: Path to saved model
            mc_dropout_samples: Number of Monte Carlo samples for uncertainty
            
        Returns:
            DataFrame with predictions and uncertainty
        """
        logger.info(f"Making LSTM predictions with {len(df)} samples")
        
        try:
            # Load model
            checkpoint = torch.load(model_path, map_location='cpu')
            self.scaler = checkpoint['scaler']
            self.feature_columns = checkpoint['feature_columns']
            model_config = checkpoint['model_config']
            
            # Recreate model
            self.model = self._create_model(model_config['input_size'])
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            # Prepare sequences
            sequences, _ = self._prepare_sequences(df, target_col='dummy')  # No target needed
            
            if len(sequences) == 0:
                # Handle case where we don't have enough history
                predictions = np.zeros(len(df))
                uncertainty = np.ones(len(df)) * 0.1  # Default uncertainty
            else:
                # Convert to tensor
                X = torch.FloatTensor(sequences)
                
                # Monte Carlo Dropout for uncertainty estimation
                predictions = []
                uncertainties = []
                
                with torch.no_grad():
                    # Enable dropout for uncertainty estimation
                    self.model.train()
                    
                    mc_samples = []
                    for _ in range(mc_dropout_samples):
                        outputs = self.model(X)
                        mc_samples.append(outputs.numpy())
                    
                    mc_samples = np.array(mc_samples)
                    predictions = np.mean(mc_samples, axis=0).flatten()
                    uncertainties = np.std(mc_samples, axis=0).flatten()
                
                # Pad predictions if we have fewer sequences than original data
                if len(predictions) < len(df):
                    pad_length = len(df) - len(predictions)
                    predictions = np.concatenate([np.zeros(pad_length), predictions])
                    uncertainties = np.concatenate([np.ones(pad_length) * 0.1, uncertainties])
            
            # Create results dataframe
            results = df.copy()
            results['yhat'] = predictions
            results['sigma'] = uncertainties
            results['z'] = np.where(uncertainties > 0, 
                                  (results.get('amount_btc', 0) - predictions) / uncertainties, 
                                  0)
            
            # Add explainability features
            results['model_confidence'] = 1.0 / (1.0 + uncertainties)  # Higher confidence = lower uncertainty
            results['cluster_label'] = 'lstm_group_a'
            results['top_features'] = str(self.feature_columns[:5])  # Top 5 features
            
            logger.info(f"LSTM predictions completed. Mean uncertainty: {np.mean(uncertainties):.4f}")
            
            return results
            
        except Exception as e:
            logger.error(f"LSTM prediction failed: {str(e)}")
            # Return fallback predictions
            results = df.copy()
            results['yhat'] = 0.0
            results['sigma'] = 1.0
            results['z'] = 0.0
            results['model_confidence'] = 0.5
            results['cluster_label'] = 'lstm_group_a'
            results['top_features'] = 'fallback'
            return results

def main():
    """Example usage and testing"""
    import pandas as pd
    import numpy as np
    
    # Create sample data for testing
    np.random.seed(42)
    n_samples = 1000
    
    sample_data = pd.DataFrame({
        'address': [f'addr_{i}' for i in range(n_samples)],
        'amount_btc': np.random.exponential(0.1, n_samples),
        'feature_1': np.random.normal(0, 1, n_samples),
        'feature_2': np.random.normal(0, 1, n_samples),
        'feature_3': np.random.normal(0, 1, n_samples),
        'std_btc_30': np.random.exponential(0.05, n_samples)
    })
    
    # Initialize model
    model = LSTMPredictor(sequence_length=5)
    
    # Train model
    metrics = model.train(sample_data, 'models/lstm_test.pt', epochs=10)
    print("Training Metrics:", metrics)
    
    # Make predictions
    predictions = model.predict(sample_data, 'models/lstm_test.pt')
    print("Prediction columns:", predictions.columns.tolist())
    print("Sample predictions:", predictions[['yhat', 'sigma', 'z']].head())

if __name__ == "__main__":
    main()


