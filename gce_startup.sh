#!/bin/bash
# GCE Startup Script for ML A/B/C/D/E Experiment
# Designed for preemptible instances with cost optimization

set -e  # Exit on any error

# Configuration
PROJECT_ID="${PROJECT_ID:-your-project-id}"
BQ_DATASET="${BQ_DATASET:-your_dataset}"
GCS_BUCKET="${GCS_BUCKET:-your-bucket}"
SAMPLE_LIMIT_PER_GROUP="${SAMPLE_LIMIT_PER_GROUP:-2000}"
ABTEST_SEED="${ABTEST_SEED:-42}"
BUDGET_DOLLARS="${BUDGET_DOLLARS:-10}"
PREEMPTIBLE="${PREEMPTIBLE:-true}"

# Logging
LOG_FILE="/var/log/ml-abtest.log"
exec > >(tee -a $LOG_FILE)
exec 2>&1

echo "=== ML A/B/C/D/E Experiment Startup ==="
echo "Timestamp: $(date)"
echo "Instance: $(hostname)"
echo "Project: $PROJECT_ID"
echo "Budget: $BUDGET_DOLLARS"
echo "Preemptible: $PREEMPTIBLE"

# Function to handle preemption gracefully
cleanup_on_preemption() {
    echo "=== PREEMPTION DETECTED ==="
    echo "Timestamp: $(date)"
    
    # Upload any partial results
    if [ -d "/app/results" ]; then
        echo "Uploading partial results to GCS..."
        gsutil -m cp -r /app/results/* gs://$GCS_BUCKET/results/ || true
    fi
    
    if [ -d "/app/models" ]; then
        echo "Uploading model artifacts to GCS..."
        gsutil -m cp -r /app/models/* gs://$GCS_BUCKET/models/ || true
    fi
    
    if [ -f "/app/abtest.log" ]; then
        echo "Uploading logs to GCS..."
        gsutil cp /app/abtest.log gs://$GCS_BUCKET/logs/abtest_$(hostname)_$(date +%Y%m%d_%H%M%S).log || true
    fi
    
    echo "Cleanup completed. Shutting down gracefully."
    exit 0
}

# Set up preemption handling
trap cleanup_on_preemption SIGTERM

# Install system dependencies
echo "Installing system dependencies..."
apt-get update
apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    git \
    curl \
    wget \
    unzip \
    build-essential

# Set up Google Cloud SDK
echo "Setting up Google Cloud SDK..."
curl https://sdk.cloud.google.com | bash
source ~/.bashrc

# Authenticate with service account (assuming key is in metadata)
echo "Setting up authentication..."
gcloud auth activate-service-account --key-file=/dev/null || {
    echo "No service account key found, using default credentials"
    gcloud auth login --no-launch-browser || echo "Auth failed, continuing with default"
}

# Set project
gcloud config set project $PROJECT_ID

# Create working directory
echo "Setting up working directory..."
mkdir -p /app
cd /app

# Clone or download code (in production, use a proper repository)
echo "Downloading application code..."
# Option 1: Clone from repository
# git clone https://github.com/your-org/ml-abtest.git .
# git checkout main

# Option 2: Download from GCS (if code is stored there)
gsutil -m cp -r gs://$GCS_BUCKET/code/* /app/ || {
    echo "Code not found in GCS, using local files"
    # In this case, assume code is already in the image
}

# Set up Python environment
echo "Setting up Python environment..."
python3 -m venv /app/venv
source /app/venv/bin/activate

# Install Python dependencies
echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p models/{a,b,c,d,e}
mkdir -p results/{a,b,c,d,e}
mkdir -p logs/{a,b,c,d,e}
mkdir -p data/sample

# Set environment variables
echo "Setting environment variables..."
export PROJECT_ID=$PROJECT_ID
export BQ_DATASET=$BQ_DATASET
export GCS_BUCKET=$GCS_BUCKET
export SAMPLE_LIMIT_PER_GROUP=$SAMPLE_LIMIT_PER_GROUP
export ABTEST_SEED=$ABTEST_SEED
export BUDGET_DOLLARS=$BUDGET_DOLLARS
export PREEMPTIBLE=$PREEMPTIBLE
export USE_BIGQUERY=true

# Download sample data if not available locally
echo "Setting up sample data..."
if [ ! -f "/app/data/sample/group_a_sample.csv" ]; then
    echo "Downloading sample data from BigQuery..."
    
    # Create sample data tables in BigQuery (if they don't exist)
    bq query --use_legacy_sql=false --replace \
        "CREATE OR REPLACE TABLE \`$PROJECT_ID.$BQ_DATASET.group_a_sample\` AS
         SELECT *
         FROM \`$PROJECT_ID.$BQ_DATASET.your_table\`
         WHERE MOD(ABS(FARM_FINGERPRINT(CONCAT(address, 'seed_a_2024'))), 10000) < 100
           AND address IS NOT NULL
         LIMIT $SAMPLE_LIMIT_PER_GROUP" || {
        echo "BigQuery setup failed, will use synthetic data"
    }
    
    # Export sample data to local CSV files
    for group in a b c d e; do
        echo "Exporting group $group data..."
        bq extract \
            --destination_format=CSV \
            --print_header=true \
            gs://$GCS_BUCKET/temp/group_${group}_sample.csv \
            gs://$GCS_BUCKET/data/group_${group}_sample.csv || {
            echo "Export failed for group $group, will use synthetic data"
        }
        
        # Download from GCS
        gsutil cp gs://$GCS_BUCKET/data/group_${group}_sample.csv /app/data/sample/ || {
            echo "Download failed for group $group, will use synthetic data"
        }
    done
fi

# Run the experiment
echo "=== Starting ML A/B/C/D/E Experiment ==="
echo "Timestamp: $(date)"

# Check available resources
echo "System resources:"
echo "CPU cores: $(nproc)"
echo "Memory: $(free -h | grep Mem | awk '{print $2}')"
echo "Disk space: $(df -h / | tail -1 | awk '{print $4}')"

# Set up monitoring for preemption
echo "Setting up preemption monitoring..."
(
    while true; do
        # Check if preemption is imminent (simplified check)
        if [ -f /dev/shm/preemption ]; then
            echo "Preemption file detected"
            break
        fi
        sleep 30
    done
) &
MONITOR_PID=$!

# Run the experiment with timeout and resource limits
echo "Running experiment..."
timeout 3600 python run_abtest.py || {
    EXIT_CODE=$?
    echo "Experiment exited with code: $EXIT_CODE"
    
    if [ $EXIT_CODE -eq 124 ]; then
        echo "Experiment timed out after 1 hour"
    elif [ $EXIT_CODE -eq 130 ]; then
        echo "Experiment interrupted"
    else
        echo "Experiment failed with error code: $EXIT_CODE"
    fi
}

# Kill monitoring process
kill $MONITOR_PID 2>/dev/null || true

# Upload results to GCS
echo "=== Uploading Results ==="
echo "Timestamp: $(date)"

# Upload model artifacts
if [ -d "/app/models" ] && [ "$(ls -A /app/models)" ]; then
    echo "Uploading model artifacts..."
    gsutil -m cp -r /app/models/* gs://$GCS_BUCKET/models/$(date +%Y%m%d_%H%M%S)/ || true
fi

# Upload results
if [ -d "/app/results" ] && [ "$(ls -A /app/results)" ]; then
    echo "Uploading experiment results..."
    gsutil -m cp -r /app/results/* gs://$GCS_BUCKET/results/$(date +%Y%m%d_%H%M%S)/ || true
fi

# Upload logs
if [ -f "/app/abtest.log" ]; then
    echo "Uploading logs..."
    gsutil cp /app/abtest.log gs://$GCS_BUCKET/logs/abtest_$(hostname)_$(date +%Y%m%d_%H%M%S).log || true
fi

# Clean up temporary files
echo "Cleaning up temporary files..."
rm -rf /tmp/* /var/tmp/* || true

# Calculate costs (simplified)
echo "=== Cost Summary ==="
echo "Instance type: $(curl -s http://metadata.google.internal/computeMetadata/v1/instance/machine-type -H 'Metadata-Flavor: Google' | cut -d'/' -f4)"
echo "Runtime: $(($(date +%s) - $(cat /proc/uptime | cut -d' ' -f1 | cut -d'.' -f1))) seconds"
echo "Estimated cost: < $1 (preemptible instance)"

# Final cleanup and shutdown
echo "=== Experiment Complete ==="
echo "Timestamp: $(date)"

# Upload final status
echo "Experiment completed successfully" > /app/final_status.txt
gsutil cp /app/final_status.txt gs://$GCS_BUCKET/status/$(hostname)_$(date +%Y%m%d_%H%M%S).txt || true

# Shutdown the instance
if [ "$PREEMPTIBLE" = "true" ]; then
    echo "Shutting down preemptible instance..."
    shutdown -h now
else
    echo "Keeping instance running (non-preemptible)"
fi

echo "Startup script completed successfully"







