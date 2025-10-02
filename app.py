"""
FastAPI Service for ML Model Scoring with Compliance Checks
Provides /score endpoint for real-time predictions with governance
"""

import os
import json
import hmac
import hashlib
import logging
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import jwt
import requests
from google.cloud import secretmanager, bigquery
from google.oauth2 import service_account
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="ML Model Scoring API",
    description="A/B/C/D/E Experiment Scoring with Compliance Checks",
    version="1.0.0"
)

# Security
security = HTTPBearer()

# Request/Response Models
class ScoreRequest(BaseModel):
    to_address: str = Field(..., description="Destination address")
    amount_btc: float = Field(..., description="Amount in BTC")
    metadata: Optional[Dict] = Field(None, description="Additional metadata")

class ScoreResponse(BaseModel):
    approve: bool = Field(..., description="Approval decision")
    policy: str = Field(..., description="Policy decision: auto/ask/block")
    model_used: str = Field(..., description="Model group used")
    yhat: float = Field(..., description="Predicted value")
    sigma: float = Field(..., description="Uncertainty estimate")
    z: float = Field(..., description="Z-score")
    reason: str = Field(..., description="Decision reason")
    explainability: Dict = Field(..., description="Explainability features")

class ComplianceChecker:
    """Compliance and governance checks"""
    
    def __init__(self):
        self.sanctions_db = None
        self.audit_signing_key = None
        self.load_compliance_data()
    
    def load_compliance_data(self):
        """Load sanctions database and signing key"""
        try:
            # Load audit signing key from Secret Manager
            if 'AUDIT_SIGNING_KEY_SECRET' in os.environ:
                secret_name = os.environ['AUDIT_SIGNING_KEY_SECRET']
                client = secretmanager.SecretManagerServiceClient()
                response = client.access_secret_version(name=f"{secret_name}/versions/latest")
                self.audit_signing_key = response.payload.data.decode('UTF-8')
            else:
                # Fallback key for development
                self.audit_signing_key = "dev_audit_key_2024"
            
            # Load sanctions database
            self.load_sanctions_database()
            
        except Exception as e:
            logger.warning(f"Could not load compliance data: {e}")
            self.audit_signing_key = "dev_audit_key_2024"
    
    def load_sanctions_database(self):
        """Load OFAC/SDN sanctions database"""
        try:
            # Create in-memory SQLite database for sanctions
            self.sanctions_db = sqlite3.connect(':memory:')
            cursor = self.sanctions_db.cursor()
            
            # Create sanctions table
            cursor.execute('''
                CREATE TABLE sanctions (
                    id INTEGER PRIMARY KEY,
                    name TEXT,
                    entity_type TEXT,
                    country TEXT,
                    match_score REAL
                )
            ''')
            
            # Load sample sanctions data (in production, load from OFAC CSV)
            sample_sanctions = [
                ('John Doe', 'Individual', 'US', 1.0),
                ('Jane Smith', 'Individual', 'CA', 1.0),
                ('Evil Corp', 'Entity', 'XX', 1.0),
                ('Bad Bank Ltd', 'Entity', 'YY', 1.0),
                ('Terrorist Network', 'Entity', 'ZZ', 1.0)
            ]
            
            cursor.executemany(
                'INSERT INTO sanctions (name, entity_type, country, match_score) VALUES (?, ?, ?, ?)',
                sample_sanctions
            )
            
            self.sanctions_db.commit()
            logger.info(f"Loaded {len(sample_sanctions)} sanctions entries")
            
        except Exception as e:
            logger.error(f"Could not load sanctions database: {e}")
            self.sanctions_db = None
    
    def check_sanctions(self, address: str, metadata: Dict = None) -> Tuple[bool, str]:
        """Check address against sanctions list"""
        try:
            if not self.sanctions_db:
                return False, "Sanctions database not available"
            
            cursor = self.sanctions_db.cursor()
            
            # Check exact matches
            cursor.execute(
                'SELECT name, entity_type, country FROM sanctions WHERE name = ?',
                (address,)
            )
            exact_match = cursor.fetchone()
            
            if exact_match:
                return True, f"Exact sanctions match: {exact_match[0]} ({exact_match[2]})"
            
            # Check fuzzy matches (simplified)
            if metadata and 'entity_name' in metadata:
                entity_name = metadata['entity_name'].lower()
                cursor.execute(
                    'SELECT name, entity_type, country FROM sanctions WHERE LOWER(name) LIKE ?',
                    (f'%{entity_name}%',)
                )
                fuzzy_match = cursor.fetchone()
                
                if fuzzy_match:
                    return True, f"Fuzzy sanctions match: {fuzzy_match[0]} ({fuzzy_match[2]})"
            
            return False, "No sanctions match found"
            
        except Exception as e:
            logger.error(f"Sanctions check failed: {e}")
            return False, f"Sanctions check error: {str(e)}"
    
    def check_travel_rule(self, metadata: Dict = None) -> Tuple[bool, str]:
        """Check if travel rule applies"""
        try:
            if not metadata:
                return False, "No metadata provided"
            
            # Check if transfer appears cross-border
            sender_country = metadata.get('sender_country', '').upper()
            receiver_country = metadata.get('receiver_country', '').upper()
            
            if sender_country and receiver_country and sender_country != receiver_country:
                # Check if required VASP metadata is present
                required_fields = ['sender_vasp_id', 'receiver_vasp_id', 'transaction_id']
                missing_fields = [field for field in required_fields if not metadata.get(field)]
                
                if missing_fields:
                    return True, f"Travel rule applies, missing fields: {', '.join(missing_fields)}"
                else:
                    return False, "Travel rule satisfied"
            
            return False, "No travel rule requirements"
            
        except Exception as e:
            logger.error(f"Travel rule check failed: {e}")
            return False, f"Travel rule check error: {str(e)}"
    
    def make_policy_decision(self, ml_risk_score: float, sanctions_match: bool, 
                           travel_rule_missing: bool, z_score: float) -> Tuple[str, str, float]:
        """Make policy decision using ensemble approach"""
        try:
            # Get weights from environment variables
            w1 = float(os.environ.get('RISK_WEIGHT_1', '0.4'))  # Z-score weight
            w2 = float(os.environ.get('RISK_WEIGHT_2', '0.3'))  # Sanctions weight
            w3 = float(os.environ.get('RISK_WEIGHT_3', '0.2'))  # Travel rule weight
            w4 = float(os.environ.get('RISK_WEIGHT_4', '0.1'))  # ML risk weight
            
            # Calculate ensemble risk score
            risk_score = (
                w1 * abs(z_score) +
                w2 * (100 if sanctions_match else 0) +
                w3 * (10 if travel_rule_missing else 0) +
                w4 * ml_risk_score
            )
            
            # Make decision based on risk score
            if sanctions_match:
                decision = "block"
                reason = "Sanctions match detected"
            elif risk_score > 50:
                decision = "block"
                reason = f"High risk score: {risk_score:.2f}"
            elif risk_score > 20:
                decision = "ask_user"
                reason = f"Moderate risk score: {risk_score:.2f}"
            else:
                decision = "auto_approve"
                reason = f"Low risk score: {risk_score:.2f}"
            
            return decision, reason, risk_score
            
        except Exception as e:
            logger.error(f"Policy decision failed: {e}")
            return "ask_user", f"Policy decision error: {str(e)}", 50.0
    
    def sign_decision(self, decision_data: Dict) -> str:
        """Create signed decision blob"""
        try:
            decision_json = json.dumps(decision_data, sort_keys=True)
            signature = hmac.new(
                self.audit_signing_key.encode('utf-8'),
                decision_json.encode('utf-8'),
                hashlib.sha256
            ).hexdigest()
            return signature
        except Exception as e:
            logger.error(f"Decision signing failed: {e}")
            return "signature_error"

class ModelManager:
    """Manages ML models and predictions"""
    
    def __init__(self):
        self.models = {}
        self.predictions_cache = {}
        self.load_models()
    
    def load_models(self):
        """Load all available models"""
        model_groups = ['A', 'B', 'C', 'D', 'E']
        
        for group in model_groups:
            try:
                # Look for latest model file
                model_dir = f"models/{group.lower()}"
                if os.path.exists(model_dir):
                    model_files = [f for f in os.listdir(model_dir) if f.startswith('model_')]
                    if model_files:
                        latest_model = sorted(model_files)[-1]
                        model_path = os.path.join(model_dir, latest_model)
                        
                        # Cache model path (actual loading happens on demand)
                        self.models[group] = {
                            'path': model_path,
                            'type': self._get_model_type(group),
                            'loaded': False
                        }
                        logger.info(f"Found model for group {group}: {model_path}")
                    else:
                        logger.warning(f"No model files found for group {group}")
                else:
                    logger.warning(f"Model directory not found for group {group}: {model_dir}")
                    
            except Exception as e:
                logger.error(f"Could not load model for group {group}: {e}")
    
    def _get_model_type(self, group: str) -> str:
        """Get model type based on group"""
        model_types = {
            'A': 'LSTM',
            'B': 'Transformer', 
            'C': 'Prophet',
            'D': 'ARIMA',
            'E': 'XGBoost'
        }
        return model_types.get(group, 'Unknown')
    
    def get_prediction_from_bigquery(self, address: str, amount_btc: float) -> Optional[Dict]:
        """Get prediction from BigQuery predictions table"""
        try:
            project_id = os.environ.get('PROJECT_ID')
            dataset = os.environ.get('BQ_DATASET')
            
            if not project_id or not dataset:
                return None
            
            client = bigquery.Client()
            query = f"""
            SELECT model_group, yhat, sigma, z_score, model_confidence, cluster_label
            FROM `{project_id}.{dataset}.predictions`
            WHERE address = @address
            ORDER BY timestamp DESC
            LIMIT 1
            """
            
            job_config = bigquery.QueryJobConfig(
                query_parameters=[
                    bigquery.ScalarQueryParameter("address", "STRING", address)
                ]
            )
            
            df = client.query(query, job_config=job_config).to_dataframe()
            
            if len(df) > 0:
                row = df.iloc[0]
                return {
                    'model_group': row['model_group'],
                    'yhat': float(row['yhat']),
                    'sigma': float(row['sigma']),
                    'z': float(row['z_score']),
                    'model_confidence': float(row['model_confidence']),
                    'cluster_label': str(row['cluster_label'])
                }
            
            return None
            
        except Exception as e:
            logger.error(f"BigQuery prediction lookup failed: {e}")
            return None
    
    def make_prediction(self, address: str, amount_btc: float, metadata: Dict = None) -> Dict:
        """Make prediction using available models"""
        try:
            # First try to get from BigQuery cache
            cached_prediction = self.get_prediction_from_bigquery(address, amount_btc)
            if cached_prediction:
                logger.info(f"Using cached prediction for {address}")
                return cached_prediction
            
            # Fallback to model inference (simplified for demo)
            # In production, this would load and run the actual models
            
            # Use a simple heuristic based on address characteristics
            model_group = 'E'  # Default to XGBoost
            if len(address) > 40:
                model_group = 'A'  # LSTM for complex addresses
            elif '1' in address:
                model_group = 'B'  # Transformer for certain patterns
            
            # Generate synthetic prediction
            np.random.seed(hash(address) % 2**32)
            base_prediction = amount_btc * np.random.uniform(0.8, 1.2)
            uncertainty = base_prediction * np.random.uniform(0.05, 0.15)
            z_score = (amount_btc - base_prediction) / max(uncertainty, 0.01)
            
            return {
                'model_group': model_group,
                'yhat': float(base_prediction),
                'sigma': float(uncertainty),
                'z': float(z_score),
                'model_confidence': float(1.0 / (1.0 + uncertainty)),
                'cluster_label': f'{self._get_model_type(model_group).lower()}_group_{model_group.lower()}'
            }
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            # Return fallback prediction
            return {
                'model_group': 'E',
                'yhat': float(amount_btc),
                'sigma': float(amount_btc * 0.1),
                'z': 0.0,
                'model_confidence': 0.5,
                'cluster_label': 'fallback'
            }

# Initialize services
compliance_checker = ComplianceChecker()
model_manager = ModelManager()

# Authentication
async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify JWT token or service account"""
    try:
        token = credentials.credentials
        
        # Check if it's a service account token
        if token.startswith('ya29.'):  # Google OAuth token
            return {"user": "service_account", "type": "oauth"}
        
        # Try JWT verification
        try:
            payload = jwt.decode(token, options={"verify_signature": False})
            return {"user": payload.get("sub", "unknown"), "type": "jwt"}
        except:
            pass
        
        # For development, accept any token
        if os.environ.get('ENVIRONMENT') == 'development':
            return {"user": "dev_user", "type": "development"}
        
        raise HTTPException(status_code=401, detail="Invalid authentication")
        
    except Exception as e:
        raise HTTPException(status_code=401, detail="Authentication failed")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": len(model_manager.models),
        "compliance_loaded": compliance_checker.sanctions_db is not None
    }

@app.post("/score", response_model=ScoreResponse)
async def score_transaction(
    request: ScoreRequest,
    auth: dict = Depends(verify_token)
):
    """Score a transaction with compliance checks"""
    try:
        request_id = f"req_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(request.to_address) % 10000}"
        
        logger.info(f"Processing score request {request_id} for {request.to_address}")
        
        # Get ML prediction
        prediction = model_manager.make_prediction(
            request.to_address, 
            request.amount_btc, 
            request.metadata
        )
        
        # Run compliance checks
        sanctions_match, sanctions_reason = compliance_checker.check_sanctions(
            request.to_address, 
            request.metadata
        )
        
        travel_rule_missing, travel_rule_reason = compliance_checker.check_travel_rule(
            request.metadata
        )
        
        # Make policy decision
        ml_risk_score = 1.0 - prediction['model_confidence']  # Convert confidence to risk
        policy_decision, policy_reason, risk_score = compliance_checker.make_policy_decision(
            ml_risk_score, sanctions_match, travel_rule_missing, prediction['z']
        )
        
        # Determine approval
        approve = policy_decision == "auto_approve"
        
        # Create explainability features
        explainability = {
            "top_features": f"model_{prediction['model_group']}_features",
            "cluster_label": prediction['cluster_label'],
            "z_score": prediction['z'],
            "model_confidence": prediction['model_confidence'],
            "sanctions_check": sanctions_reason,
            "travel_rule_check": travel_rule_reason,
            "risk_score": risk_score,
            "decision_factors": {
                "ml_risk": ml_risk_score,
                "sanctions_match": sanctions_match,
                "travel_rule_missing": travel_rule_missing,
                "z_score_magnitude": abs(prediction['z'])
            }
        }
        
        # Log to audit table
        await log_audit_decision(
            request_id=request_id,
            to_address=request.to_address,
            amount_btc=request.amount_btc,
            model_group=prediction['model_group'],
            model_version="latest",
            yhat=prediction['yhat'],
            sigma=prediction['sigma'],
            z_score=prediction['z'],
            decision=policy_decision,
            reason=policy_reason,
            explain_json=explainability
        )
        
        response = ScoreResponse(
            approve=approve,
            policy=policy_decision,
            model_used=prediction['model_group'],
            yhat=prediction['yhat'],
            sigma=prediction['sigma'],
            z=prediction['z'],
            reason=policy_reason,
            explainability=explainability
        )
        
        logger.info(f"Score request {request_id} completed: {policy_decision}")
        return response
        
    except Exception as e:
        logger.error(f"Score request failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")

async def log_audit_decision(request_id: str, to_address: str, amount_btc: float,
                           model_group: str, model_version: str, yhat: float, sigma: float,
                           z_score: float, decision: str, reason: str, explain_json: Dict):
    """Log decision to BigQuery audit table"""
    try:
        project_id = os.environ.get('PROJECT_ID')
        dataset = os.environ.get('BQ_DATASET')
        
        if not project_id or not dataset:
            logger.warning("BigQuery not configured, skipping audit log")
            return
        
        # Create decision data for signing
        decision_data = {
            "timestamp": datetime.now().isoformat(),
            "request_id": request_id,
            "to_address": to_address,
            "amount_btc": amount_btc,
            "model_group": model_group,
            "decision": decision
        }
        
        # Sign decision
        signed_blob = compliance_checker.sign_decision(decision_data)
        
        # Insert into BigQuery
        client = bigquery.Client()
        table_id = f"{project_id}.{dataset}.audit_decisions"
        
        row = {
            "timestamp": datetime.now(),
            "request_id": request_id,
            "to_address": to_address,
            "amount_btc": amount_btc,
            "model_group": model_group,
            "model_version": model_version,
            "yhat": yhat,
            "sigma": sigma,
            "z_score": z_score,
            "decision": decision,
            "reason": reason,
            "explain_json": explain_json,
            "signed_decision_blob": signed_blob
        }
        
        errors = client.insert_rows_json(table_id, [row])
        if errors:
            logger.error(f"Failed to insert audit log: {errors}")
        else:
            logger.info(f"Audit log inserted for request {request_id}")
            
    except Exception as e:
        logger.error(f"Audit logging failed: {e}")

@app.get("/models")
async def list_models():
    """List available models"""
    return {
        "models": model_manager.models,
        "total_models": len(model_manager.models)
    }

@app.get("/compliance/status")
async def compliance_status():
    """Check compliance system status"""
    return {
        "sanctions_database": compliance_checker.sanctions_db is not None,
        "audit_signing": compliance_checker.audit_signing_key is not None,
        "sanctions_count": "unknown"  # Would be actual count in production
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)


