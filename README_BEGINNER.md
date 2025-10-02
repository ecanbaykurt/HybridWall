# 🚀 ML A/B/C/D/E Experiment Framework - Beginner's Guide

**A complete machine learning experiment framework with 5 different models, compliance checks, and cost-optimized deployment on Google Cloud Platform.**

## 🎯 What This Does

This framework runs a scientific experiment comparing 5 different ML models:
- **Group A**: LSTM Neural Network (1% of your data)
- **Group B**: Transformer Model (1.25% of your data)  
- **Group C**: Prophet Time Series (1.25% of your data)
- **Group D**: ARIMA Statistical Model (1.25% of your data)
- **Group E**: XGBoost Gradient Boosting (1.25% of your data)

Each model predicts transaction amounts and includes uncertainty estimation, explainability features, and compliance checks for financial applications.

---

## 📋 Prerequisites

### What You Need Before Starting:
- **Google Cloud Account** with billing enabled
- **Python 3.9+** installed on your computer
- **Basic command line knowledge**
- **Your transaction/address dataset** (CSV format)

### Estimated Costs:
- **Local Testing**: $0 (runs on your computer)
- **Cloud Deployment**: ~$5-10 (using preemptible instances)
- **API Service**: ~$1-2/month (Cloud Run)

---

## 🚀 Step-by-Step Setup (Beginner Friendly)

### **STEP 1: Set Up Google Cloud Project** ⏱️ 15 minutes

#### 1.1 Create Google Cloud Project
1. Go to [Google Cloud Console](https://console.cloud.google.com)
2. Click **"Select a project"** → **"New Project"**
3. Name your project: `ml-abtest-project`
4. Click **"Create"**

#### 1.2 Enable Billing
1. Go to **"Billing"** in the left menu
2. Click **"Link a billing account"**
3. Add your credit card (you'll only be charged ~$5-10)

#### 1.3 Enable Required APIs
1. Go to **"APIs & Services"** → **"Library"**
2. Search and enable these APIs:
   - **BigQuery API**
   - **Cloud Storage API**
   - **Secret Manager API**
   - **Compute Engine API**
   - **Cloud Run API**

#### 1.4 Create Service Account (Your API Key)
1. Go to **"IAM & Admin"** → **"Service Accounts"**
2. Click **"Create Service Account"**
3. Name: `ml-abtest-service`
4. Role: **"BigQuery Admin"** + **"Storage Admin"** + **"Secret Manager Admin"**
5. Click **"Done"**
6. Click on your service account → **"Keys"** → **"Add Key"** → **"Create New Key"**
7. Choose **"JSON"** → **"Create"**
8. **Download the JSON file** and save it as `service-account-key.json`

#### 1.5 Install Google Cloud SDK
```bash
# On Mac/Linux:
curl https://sdk.cloud.google.com | bash
source ~/.bashrc

# On Windows:
# Download and install from: https://cloud.google.com/sdk/docs/install

# Authenticate:
gcloud auth login
gcloud config set project ml-abtest-project
```

---

### **STEP 2: Prepare Your Data** ⏱️ 10 minutes

#### 2.1 Create Your Dataset
1. Go to **"BigQuery"** in Google Cloud Console
2. Click **"Create Dataset"**
3. Dataset ID: `ml_experiment`
4. Click **"Create Dataset"**

#### 2.2 Upload Your Data
1. In BigQuery, click **"Create Table"**
2. Choose **"Upload"** → Select your CSV file
3. Table name: `transactions`
4. **Required columns** in your CSV:
   ```
   address,amount_btc,timestamp,feature_1,feature_2,feature_3,std_btc_30
   ```
5. Click **"Create Table"**

#### 2.3 Create Sample Data (If You Don't Have Real Data)
```bash
# Create sample CSV file
python -c "
import pandas as pd
import numpy as np
import datetime

# Generate 1000 sample records
data = {
    'address': [f'addr_{i}' for i in range(1000)],
    'amount_btc': np.random.exponential(0.1, 1000),
    'timestamp': pd.date_range('2024-01-01', periods=1000, freq='H'),
    'feature_1': np.random.normal(0, 1, 1000),
    'feature_2': np.random.normal(0, 1, 1000),
    'feature_3': np.random.normal(0, 1, 1000),
    'std_btc_30': np.random.exponential(0.05, 1000)
}

df = pd.DataFrame(data)
df.to_csv('sample_data.csv', index=False)
print('Created sample_data.csv with 1000 records')
"
```

---

### **STEP 3: Set Up the ML Framework** ⏱️ 20 minutes

#### 3.1 Download and Install
```bash
# Create project directory
mkdir ml-abtest
cd ml-abtest

# Download all files (or copy from your source)
# Make sure you have these files:
# - model_lstm.py
# - model_transformer.py  
# - model_prophet.py
# - model_arima.py
# - model_xgboost.py
# - run_abtest.py
# - app.py
# - bigquery_sampling.sql
# - requirements.txt
# - Dockerfile
# - gce_startup.sh
# - tests/test_models.py

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### 3.2 Configure Environment Variables
```bash
# Set your project details
export PROJECT_ID="ml-abtest-project"  # Your project ID
export BQ_DATASET="ml_experiment"      # Your dataset name
export FEATURE_TABLE="transactions"    # Your table name
export GCS_BUCKET="ml-abtest-bucket"   # Will create this
export ABTEST_SEED="42"
export SAMPLE_LIMIT_PER_GROUP="500"    # Start small for testing
export BUDGET_DOLLARS="10"
export PREEMPTIBLE="true"
export FULL_TRAIN="false"

# Set authentication
export GOOGLE_APPLICATION_CREDENTIALS="path/to/your/service-account-key.json"
```

#### 3.3 Create Cloud Storage Bucket
```bash
# Create bucket for storing results
gsutil mb gs://ml-abtest-bucket
```

#### 3.4 Set Up Secret Manager
```bash
# Create audit signing key
echo "audit-key-$(date +%s)" | gcloud secrets create audit-signing-key --data-file=-
```

---

### **STEP 4: Test Locally First** ⏱️ 10 minutes

#### 4.1 Run Unit Tests
```bash
# Test all models work correctly
python -m pytest tests/ -v
```

#### 4.2 Test with Synthetic Data (No BigQuery Needed)
```bash
# This creates fake data and tests all models
export USE_BIGQUERY=false
python run_abtest.py
```

#### 4.3 Test with Real Data
```bash
# This uses your BigQuery data
export USE_BIGQUERY=true
python run_abtest.py
```

#### 4.4 Test API Service
```bash
# Start the API service
python app.py

# In another terminal, test it:
curl -X POST "http://localhost:8080/score" \
     -H "Content-Type: application/json" \
     -d '{
       "to_address": "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa",
       "amount_btc": 0.001,
       "metadata": {
         "sender_country": "US",
         "receiver_country": "CA"
       }
     }'
```

---

### **STEP 5: Deploy to Cloud (Optional)** ⏱️ 30 minutes

#### 5.1 Deploy Training Job
```bash
# Build Docker image
docker build --target training -t gcr.io/ml-abtest-project/ml-abtest .
docker push gcr.io/ml-abtest-project/ml-abtest

# Create preemptible instance for training
gcloud compute instances create ml-abtest-training \
    --zone=us-central1-a \
    --machine-type=e2-medium \
    --preemptible \
    --image-family=ubuntu-2004-lts \
    --image-project=ubuntu-os-cloud \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --metadata-from-file startup-script=gce_startup.sh \
    --metadata PROJECT_ID=ml-abtest-project,BQ_DATASET=ml_experiment,GCS_BUCKET=ml-abtest-bucket
```

#### 5.2 Deploy API Service
```bash
# Build API image
docker build --target api-minimal -t gcr.io/ml-abtest-project/ml-abtest-api .
docker push gcr.io/ml-abtest-project/ml-abtest-api

# Deploy to Cloud Run
gcloud run deploy ml-abtest-api \
    --image gcr.io/ml-abtest-project/ml-abtest-api \
    --platform managed \
    --region us-central1 \
    --memory 2Gi \
    --cpu 2 \
    --max-instances 10 \
    --allow-unauthenticated
```

---

## 🔍 What Happens When You Run It

### **Local Testing Results:**
- Creates 5 model files in `models/` directory
- Generates predictions with uncertainty estimates
- Saves results to `results/` directory
- Shows performance metrics (MAE, RMSE, F1, etc.)

### **Cloud Deployment Results:**
- Trains models on preemptible instances (cost ~$2-5)
- Saves models to Google Cloud Storage
- Deploys API service for real-time scoring
- Logs all decisions to BigQuery for audit

---

## 📊 Understanding the Results

### **Model Performance Metrics:**
- **MAE (Mean Absolute Error)**: Lower is better
- **RMSE (Root Mean Square Error)**: Lower is better  
- **F1 Score**: Higher is better (0-1 scale)
- **Precision/Recall**: Higher is better
- **Calibration Error**: Lower is better

### **Uncertainty Estimates:**
- **yhat**: Model prediction
- **sigma**: Uncertainty (standard deviation)
- **z**: Z-score = (actual - predicted) / uncertainty
- **model_confidence**: 1 / (1 + uncertainty)

### **Compliance Checks:**
- **Sanctions Screening**: Checks against OFAC/SDN lists
- **Travel Rule**: Validates cross-border transaction metadata
- **Policy Decision**: auto_approve/ask_user/block

---

## 🚨 Troubleshooting

### **Common Issues & Solutions:**

#### 1. "Permission Denied" Errors
```bash
# Fix: Re-authenticate
gcloud auth login
gcloud auth application-default login
export GOOGLE_APPLICATION_CREDENTIALS="path/to/service-account-key.json"
```

#### 2. "No Data Found" Errors
```bash
# Fix: Check your BigQuery table has data
bq query "SELECT COUNT(*) FROM ml_experiment.transactions"
```

#### 3. "Memory Error" During Training
```bash
# Fix: Reduce sample size
export SAMPLE_LIMIT_PER_GROUP="200"
```

#### 4. "Model File Not Found" Errors
```bash
# Fix: Check if training completed successfully
ls -la models/
```

### **Check Logs:**
```bash
# Local logs
tail -f abtest.log

# Cloud logs
gsutil cat gs://ml-abtest-bucket/logs/abtest_*.log
```

---

## 💰 Cost Optimization Tips

### **For $10 Budget:**
1. **Start Small**: Use `SAMPLE_LIMIT_PER_GROUP="500"`
2. **Use Preemptible**: Set `PREEMPTIBLE="true"`
3. **Monitor Costs**: Check GCP billing dashboard
4. **Stop When Done**: Delete instances after training

### **Cost Breakdown:**
- **Preemptible Instance**: ~$0.50-2.00/hour
- **BigQuery**: ~$0.01-0.05 per GB processed
- **Cloud Storage**: ~$0.02/GB/month
- **Cloud Run**: ~$0.10-0.50/month

---

## 🎯 Next Steps After Setup

### **Immediate Actions:**
1. ✅ **Run local test**: `python run_abtest.py`
2. ✅ **Check results**: Look in `results/` directory
3. ✅ **Test API**: `python app.py` and test endpoints

### **Production Deployment:**
1. **Scale up data**: Increase `SAMPLE_LIMIT_PER_GROUP`
2. **Deploy to cloud**: Use Docker and GCP commands
3. **Monitor performance**: Check logs and metrics
4. **Set up alerts**: Configure billing and error alerts

### **Advanced Configuration:**
1. **Adjust model parameters**: Edit model files
2. **Change sampling**: Modify `bigquery_sampling.sql`
3. **Custom compliance**: Update policy weights
4. **Add monitoring**: Set up dashboards

---

## 📞 Getting Help

### **If You Get Stuck:**
1. **Check logs**: Look for error messages
2. **Run tests**: `python -m pytest tests/ -v`
3. **Verify setup**: Check all environment variables
4. **Start over**: Delete and recreate if needed

### **Common Commands:**
```bash
# Check if everything is working
python -c "import torch, pandas, numpy, sklearn; print('All imports successful')"

# Test individual model
python model_lstm.py

# Check BigQuery connection
bq query "SELECT COUNT(*) FROM ml_experiment.transactions"

# Check GCS bucket
gsutil ls gs://ml-abtest-bucket/
```

---

## 🎉 Success Indicators

### **You'll Know It's Working When:**
- ✅ Unit tests pass: `python -m pytest tests/ -v`
- ✅ Local experiment runs: `python run_abtest.py`
- ✅ Models are created in `models/` directory
- ✅ Results are saved in `results/` directory
- ✅ API responds: `curl http://localhost:8080/health`

### **Expected Output:**
```
=== A/B/C/D/E EXPERIMENT SUMMARY ===

Group A:
  Training: SUCCESS - MAE: 0.0234
  Evaluation: SUCCESS - MAE: 0.0256, F1: 0.8234

Group B:
  Training: SUCCESS - MAE: 0.0198
  Evaluation: SUCCESS - MAE: 0.0212, F1: 0.8456

... (and so on for all groups)

Total Duration: 245.67 seconds
Results saved to: results/summary_*.json
```

---

**🚀 Ready to start? Begin with Step 1 and let me know if you need help with any specific part!**






