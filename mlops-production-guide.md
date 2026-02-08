# MLOps Production Deployment Guide
## From Jupyter Notebook to Enterprise-Scale ML Systems

---

## Table of Contents
1. [Overview & Architecture](#1-overview--architecture)
2. [Local Development Best Practices](#2-local-development-best-practices)
3. [Containerization with Docker](#3-containerization-with-docker)
4. [MLOps on Google Cloud Platform (GCP)](#4-mlops-on-google-cloud-platform-gcp)
5. [MLOps on Amazon Web Services (AWS)](#5-mlops-on-amazon-web-services-aws)
6. [MLOps on Microsoft Azure](#6-mlops-on-microsoft-azure)
7. [Kubernetes Deployment](#7-kubernetes-deployment)
8. [Model Versioning & Registry](#8-model-versioning--registry)
9. [Data Provenance & Lineage](#9-data-provenance--lineage)
10. [Drift Detection & Auto-Retraining](#10-drift-detection--auto-retraining)
11. [CI/CD Pipelines](#11-cicd-pipelines)
12. [Monitoring & Observability](#12-monitoring--observability)
13. [Security Best Practices](#13-security-best-practices)

---

## 1. Overview & Architecture

### MLOps Maturity Levels

| Level | Description | Characteristics |
|-------|-------------|-----------------|
| 0 | Manual | Jupyter notebooks, manual deployment |
| 1 | ML Pipeline Automation | Automated training, manual deployment |
| 2 | CI/CD Pipeline Automation | Automated training + deployment |
| 3 | Full MLOps | Automated everything + monitoring + retraining |

### Target Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              MLOps Architecture                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │   Feature    │───▶│   Training   │───▶│    Model     │                  │
│  │    Store     │    │   Pipeline   │    │   Registry   │                  │
│  └──────────────┘    └──────────────┘    └──────────────┘                  │
│         │                   │                   │                           │
│         ▼                   ▼                   ▼                           │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │     Data     │    │  Experiment  │    │   Serving    │                  │
│  │   Lineage    │    │   Tracking   │    │ Infrastructure│                  │
│  └──────────────┘    └──────────────┘    └──────────────┘                  │
│         │                   │                   │                           │
│         └───────────────────┴───────────────────┘                           │
│                             │                                               │
│                             ▼                                               │
│                    ┌──────────────┐                                         │
│                    │  Monitoring  │                                         │
│                    │  & Alerting  │                                         │
│                    └──────────────┘                                         │
│                             │                                               │
│                             ▼                                               │
│                    ┌──────────────┐                                         │
│                    │   Drift      │◀──── Trigger Retraining                 │
│                    │  Detection   │                                         │
│                    └──────────────┘                                         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Local Development Best Practices

### 2.1 Project Structure

```
ml-project/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── cd-staging.yml
│       └── cd-production.yml
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_experimentation.ipynb
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── ingestion.py
│   │   ├── validation.py
│   │   └── preprocessing.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── build_features.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   ├── serving/
│   │   ├── __init__.py
│   │   ├── app.py
│   │   └── schemas.py
│   └── monitoring/
│       ├── __init__.py
│       └── drift_detection.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── configs/
│   ├── config.yaml
│   ├── model_config.yaml
│   └── serving_config.yaml
├── pipelines/
│   ├── training_pipeline.py
│   ├── inference_pipeline.py
│   └── monitoring_pipeline.py
├── infrastructure/
│   ├── terraform/
│   ├── kubernetes/
│   └── docker/
├── Dockerfile
├── Dockerfile.training
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── setup.py
├── pyproject.toml
├── Makefile
└── README.md
```

### 2.2 Converting Notebook to Production Code

#### Step 1: Extract Functions from Notebook

```python
# src/models/train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import xgboost as xgb
import mlflow
import mlflow.xgboost
from typing import Tuple, Dict, Any
import yaml
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/model_config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def prepare_data(
    df: pd.DataFrame, 
    target_col: str, 
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Prepare data for training."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    logger.info(f"Training set size: {len(X_train)}")
    logger.info(f"Test set size: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Dict[str, Any],
    experiment_name: str = "default"
) -> xgb.XGBRegressor:
    """Train XGBoost model with MLflow tracking."""
    
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run():
        # Log parameters
        mlflow.log_params(params)
        
        # Train model
        model = xgb.XGBRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train)],
            verbose=False
        )
        
        # Log model
        mlflow.xgboost.log_model(
            model, 
            "model",
            registered_model_name=f"{experiment_name}_model"
        )
        
        # Log feature importance
        importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        mlflow.log_dict(importance.to_dict(), "feature_importance.json")
        
        logger.info(f"Model trained and logged to MLflow")
        
    return model


def evaluate_model(
    model: xgb.XGBRegressor,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, float]:
    """Evaluate model performance."""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    predictions = model.predict(X_test)
    
    metrics = {
        'rmse': np.sqrt(mean_squared_error(y_test, predictions)),
        'mae': mean_absolute_error(y_test, predictions),
        'r2': r2_score(y_test, predictions)
    }
    
    with mlflow.start_run(nested=True):
        mlflow.log_metrics(metrics)
    
    logger.info(f"Model metrics: {metrics}")
    
    return metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--experiment-name", default="xgboost_experiment")
    args = parser.parse_args()
    
    config = load_config(args.config)
    df = pd.read_parquet(args.data_path)
    
    X_train, X_test, y_train, y_test = prepare_data(
        df, 
        target_col=config['target_column'],
        test_size=config.get('test_size', 0.2)
    )
    
    model = train_model(X_train, y_train, config['model_params'], args.experiment_name)
    metrics = evaluate_model(model, X_test, y_test)
```

#### Step 2: Configuration Files

```yaml
# configs/model_config.yaml
target_column: "sales"
test_size: 0.2
random_state: 42

model_params:
  n_estimators: 100
  max_depth: 6
  learning_rate: 0.1
  subsample: 0.8
  colsample_bytree: 0.8
  objective: "reg:squarederror"
  n_jobs: -1
  random_state: 42

feature_engineering:
  lag_features: [1, 7, 14, 28]
  rolling_windows: [7, 14, 30]
  
training:
  validation_strategy: "time_series_split"
  n_splits: 5
```

### 2.3 Setting Up Local MLflow

```bash
# Install MLflow
pip install mlflow[extras]

# Start MLflow tracking server locally
mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --default-artifact-root ./mlruns \
    --host 0.0.0.0 \
    --port 5000

# In another terminal, set the tracking URI
export MLFLOW_TRACKING_URI=http://localhost:5000
```

---

## 3. Containerization with Docker

### 3.1 Training Dockerfile

```dockerfile
# Dockerfile.training
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY configs/ ./configs/
COPY pipelines/ ./pipelines/
COPY setup.py .

# Install package
RUN pip install -e .

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Default command
ENTRYPOINT ["python", "-m", "src.models.train"]
```

### 3.2 Serving Dockerfile

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/serving/ ./src/serving/
COPY src/models/predict.py ./src/models/
COPY configs/serving_config.yaml ./configs/

# Create non-root user
RUN useradd -m -u 1000 mluser
USER mluser

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Run the application
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8080"]
```

### 3.3 FastAPI Serving Application

```python
# src/serving/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import mlflow
import pandas as pd
import numpy as np
import logging
import os
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ML Model Serving API",
    description="Production ML model serving with MLflow",
    version="1.0.0"
)

# Global model cache
model_cache = {}


class PredictionRequest(BaseModel):
    """Request schema for predictions."""
    features: Dict[str, Any]
    model_version: Optional[str] = "latest"
    
    class Config:
        schema_extra = {
            "example": {
                "features": {
                    "feature1": 1.0,
                    "feature2": 2.5,
                    "feature3": "category_a"
                },
                "model_version": "latest"
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for predictions."""
    prediction: float
    model_version: str
    timestamp: str
    request_id: str


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions."""
    instances: List[Dict[str, Any]]
    model_version: Optional[str] = "latest"


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""
    predictions: List[float]
    model_version: str
    timestamp: str
    count: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    timestamp: str


def load_model(model_name: str, version: str = "latest"):
    """Load model from MLflow registry."""
    cache_key = f"{model_name}_{version}"
    
    if cache_key not in model_cache:
        try:
            if version == "latest":
                model_uri = f"models:/{model_name}/latest"
            else:
                model_uri = f"models:/{model_name}/{version}"
            
            model_cache[cache_key] = mlflow.pyfunc.load_model(model_uri)
            logger.info(f"Loaded model: {model_uri}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise HTTPException(status_code=500, detail=f"Model loading failed: {e}")
    
    return model_cache[cache_key]


@app.on_event("startup")
async def startup_event():
    """Load default model on startup."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    model_name = os.getenv("MODEL_NAME", "xgboost_model")
    
    try:
        load_model(model_name)
        logger.info("Model loaded successfully on startup")
    except Exception as e:
        logger.warning(f"Could not load model on startup: {e}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=len(model_cache) > 0,
        timestamp=datetime.utcnow().isoformat()
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Single prediction endpoint."""
    import uuid
    
    model_name = os.getenv("MODEL_NAME", "xgboost_model")
    model = load_model(model_name, request.model_version)
    
    # Convert features to DataFrame
    df = pd.DataFrame([request.features])
    
    # Make prediction
    prediction = model.predict(df)[0]
    
    return PredictionResponse(
        prediction=float(prediction),
        model_version=request.model_version,
        timestamp=datetime.utcnow().isoformat(),
        request_id=str(uuid.uuid4())
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest):
    """Batch prediction endpoint."""
    model_name = os.getenv("MODEL_NAME", "xgboost_model")
    model = load_model(model_name, request.model_version)
    
    # Convert to DataFrame
    df = pd.DataFrame(request.instances)
    
    # Make predictions
    predictions = model.predict(df).tolist()
    
    return BatchPredictionResponse(
        predictions=predictions,
        model_version=request.model_version,
        timestamp=datetime.utcnow().isoformat(),
        count=len(predictions)
    )


@app.get("/model/info")
async def model_info():
    """Get information about loaded models."""
    return {
        "loaded_models": list(model_cache.keys()),
        "default_model": os.getenv("MODEL_NAME", "xgboost_model")
    }
```

### 3.4 Docker Compose for Local Development

```yaml
# docker-compose.yml
version: '3.8'

services:
  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.9.2
    container_name: mlflow-server
    ports:
      - "5000:5000"
    environment:
      - MLFLOW_BACKEND_STORE_URI=postgresql://mlflow:mlflow@postgres:5432/mlflow
      - MLFLOW_DEFAULT_ARTIFACT_ROOT=s3://mlflow-artifacts/
      - AWS_ACCESS_KEY_ID=${AWS_ACCESS_KEY_ID}
      - AWS_SECRET_ACCESS_KEY=${AWS_SECRET_ACCESS_KEY}
    command: >
      mlflow server 
      --backend-store-uri postgresql://mlflow:mlflow@postgres:5432/mlflow
      --default-artifact-root s3://mlflow-artifacts/
      --host 0.0.0.0
      --port 5000
    depends_on:
      - postgres
    networks:
      - mlops-network

  postgres:
    image: postgres:15
    container_name: mlflow-postgres
    environment:
      - POSTGRES_USER=mlflow
      - POSTGRES_PASSWORD=mlflow
      - POSTGRES_DB=mlflow
    volumes:
      - postgres_data:/var/lib/postgresql/data
    networks:
      - mlops-network

  minio:
    image: minio/minio
    container_name: mlflow-minio
    ports:
      - "9000:9000"
      - "9001:9001"
    environment:
      - MINIO_ROOT_USER=minioadmin
      - MINIO_ROOT_PASSWORD=minioadmin
    command: server /data --console-address ":9001"
    volumes:
      - minio_data:/data
    networks:
      - mlops-network

  model-serving:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: model-serving
    ports:
      - "8080:8080"
    environment:
      - MLFLOW_TRACKING_URI=http://mlflow:5000
      - MODEL_NAME=xgboost_model
    depends_on:
      - mlflow
    networks:
      - mlops-network

  prometheus:
    image: prom/prometheus:v2.47.0
    container_name: prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./infrastructure/prometheus/prometheus.yml:/etc/prometheus/prometheus.yml
    networks:
      - mlops-network

  grafana:
    image: grafana/grafana:10.1.0
    container_name: grafana
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - grafana_data:/var/lib/grafana
    networks:
      - mlops-network

volumes:
  postgres_data:
  minio_data:
  grafana_data:

networks:
  mlops-network:
    driver: bridge
```

### 3.5 Building and Running

```bash
# Build images
docker build -t ml-model-serving:latest -f Dockerfile .
docker build -t ml-model-training:latest -f Dockerfile.training .

# Run with docker-compose
docker-compose up -d

# View logs
docker-compose logs -f model-serving

# Run training container
docker run -v $(pwd)/data:/app/data \
    -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
    ml-model-training:latest \
    --data-path /app/data/processed/train.parquet \
    --experiment-name production_training
```

---

## 4. MLOps on Google Cloud Platform (GCP)

### 4.1 Prerequisites & Setup

```bash
# Install Google Cloud CLI
curl https://sdk.cloud.google.com | bash
exec -l $SHELL

# Initialize and authenticate
gcloud init
gcloud auth login
gcloud auth application-default login

# Set project
export PROJECT_ID="your-project-id"
gcloud config set project $PROJECT_ID

# Enable required APIs
gcloud services enable \
    aiplatform.googleapis.com \
    containerregistry.googleapis.com \
    artifactregistry.googleapis.com \
    cloudbuild.googleapis.com \
    cloudresourcemanager.googleapis.com \
    compute.googleapis.com \
    container.googleapis.com \
    ml.googleapis.com \
    storage.googleapis.com \
    bigquery.googleapis.com
```

### 4.2 Vertex AI Setup

```bash
# Create Artifact Registry for Docker images
gcloud artifacts repositories create ml-models \
    --repository-format=docker \
    --location=us-central1 \
    --description="ML model images"

# Configure Docker to use Artifact Registry
gcloud auth configure-docker us-central1-docker.pkg.dev

# Create GCS buckets for data and artifacts
gsutil mb -l us-central1 gs://${PROJECT_ID}-ml-data
gsutil mb -l us-central1 gs://${PROJECT_ID}-ml-artifacts
gsutil mb -l us-central1 gs://${PROJECT_ID}-ml-pipelines
```

### 4.3 Vertex AI Training Pipeline

```python
# pipelines/vertex_training_pipeline.py
from google.cloud import aiplatform
from google.cloud.aiplatform import pipeline_jobs
from kfp import dsl
from kfp.dsl import component, Input, Output, Dataset, Model, Metrics, Artifact
from kfp import compiler
import os

PROJECT_ID = os.getenv("PROJECT_ID")
REGION = "us-central1"
BUCKET_URI = f"gs://{PROJECT_ID}-ml-pipelines"


@component(
    base_image="python:3.10",
    packages_to_install=["pandas", "pyarrow", "google-cloud-bigquery", "db-dtypes"]
)
def extract_data(
    query: str,
    output_data: Output[Dataset]
):
    """Extract data from BigQuery."""
    from google.cloud import bigquery
    import pandas as pd
    
    client = bigquery.Client()
    df = client.query(query).to_dataframe()
    df.to_parquet(output_data.path)
    
    output_data.metadata["num_rows"] = len(df)
    output_data.metadata["columns"] = list(df.columns)


@component(
    base_image="python:3.10",
    packages_to_install=["pandas", "numpy", "scikit-learn", "pyarrow"]
)
def preprocess_data(
    input_data: Input[Dataset],
    train_data: Output[Dataset],
    test_data: Output[Dataset],
    test_size: float = 0.2
):
    """Preprocess and split data."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    
    df = pd.read_parquet(input_data.path)
    
    # Add preprocessing logic here
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
    
    train_df.to_parquet(train_data.path)
    test_df.to_parquet(test_data.path)
    
    train_data.metadata["num_rows"] = len(train_df)
    test_data.metadata["num_rows"] = len(test_df)


@component(
    base_image="python:3.10",
    packages_to_install=[
        "pandas", "numpy", "xgboost", "scikit-learn", 
        "mlflow", "google-cloud-storage", "pyarrow"
    ]
)
def train_model(
    train_data: Input[Dataset],
    model_params: dict,
    experiment_name: str,
    model: Output[Model],
    metrics: Output[Metrics]
):
    """Train XGBoost model with MLflow tracking."""
    import pandas as pd
    import xgboost as xgb
    import mlflow
    import mlflow.xgboost
    from sklearn.metrics import mean_squared_error, r2_score
    import numpy as np
    import joblib
    import os
    
    # Setup MLflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
    mlflow.set_experiment(experiment_name)
    
    # Load data
    df = pd.read_parquet(train_data.path)
    target_col = model_params.get("target_column", "target")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    with mlflow.start_run():
        # Train model
        xgb_model = xgb.XGBRegressor(**model_params.get("xgb_params", {}))
        xgb_model.fit(X, y)
        
        # Calculate metrics
        predictions = xgb_model.predict(X)
        rmse = np.sqrt(mean_squared_error(y, predictions))
        r2 = r2_score(y, predictions)
        
        # Log to MLflow
        mlflow.log_params(model_params.get("xgb_params", {}))
        mlflow.log_metrics({"train_rmse": rmse, "train_r2": r2})
        mlflow.xgboost.log_model(xgb_model, "model")
        
        # Save model artifact
        os.makedirs(os.path.dirname(model.path), exist_ok=True)
        joblib.dump(xgb_model, model.path)
        
        # Log metrics to Vertex
        metrics.log_metric("train_rmse", rmse)
        metrics.log_metric("train_r2", r2)
        
        model.metadata["framework"] = "xgboost"
        model.metadata["rmse"] = rmse


@component(
    base_image="python:3.10",
    packages_to_install=["pandas", "numpy", "xgboost", "scikit-learn", "joblib", "pyarrow"]
)
def evaluate_model(
    model: Input[Model],
    test_data: Input[Dataset],
    target_column: str,
    metrics: Output[Metrics],
    evaluation_results: Output[Artifact]
):
    """Evaluate model on test data."""
    import pandas as pd
    import numpy as np
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import joblib
    import json
    
    # Load model and data
    xgb_model = joblib.load(model.path)
    df = pd.read_parquet(test_data.path)
    
    X_test = df.drop(columns=[target_column])
    y_test = df[target_column]
    
    # Predictions
    predictions = xgb_model.predict(X_test)
    
    # Calculate metrics
    results = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions))
    }
    
    # Log metrics
    for name, value in results.items():
        metrics.log_metric(f"test_{name}", value)
    
    # Save evaluation results
    with open(evaluation_results.path, 'w') as f:
        json.dump(results, f)


@component(
    base_image="python:3.10",
    packages_to_install=["google-cloud-aiplatform"]
)
def deploy_model(
    model: Input[Model],
    metrics: Input[Metrics],
    project_id: str,
    region: str,
    endpoint_name: str,
    min_replica_count: int = 1,
    max_replica_count: int = 3,
    deployment_threshold: float = 0.8
) -> str:
    """Conditionally deploy model to Vertex AI endpoint."""
    from google.cloud import aiplatform
    
    # Check if model meets deployment threshold
    r2_score = metrics.metadata.get("test_r2", 0)
    
    if r2_score < deployment_threshold:
        return f"Model not deployed: R2 score {r2_score} below threshold {deployment_threshold}"
    
    aiplatform.init(project=project_id, location=region)
    
    # Upload model to Model Registry
    vertex_model = aiplatform.Model.upload(
        display_name=f"xgboost-model-{r2_score:.4f}",
        artifact_uri=model.uri,
        serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-2:latest"
    )
    
    # Get or create endpoint
    endpoints = aiplatform.Endpoint.list(
        filter=f'display_name="{endpoint_name}"',
        order_by="create_time desc"
    )
    
    if endpoints:
        endpoint = endpoints[0]
    else:
        endpoint = aiplatform.Endpoint.create(display_name=endpoint_name)
    
    # Deploy model
    vertex_model.deploy(
        endpoint=endpoint,
        deployed_model_display_name="xgboost-deployed",
        min_replica_count=min_replica_count,
        max_replica_count=max_replica_count,
        traffic_percentage=100
    )
    
    return f"Model deployed to endpoint: {endpoint.resource_name}"


@dsl.pipeline(
    name="ml-training-pipeline",
    description="End-to-end ML training pipeline with Vertex AI"
)
def training_pipeline(
    bq_query: str,
    model_params: dict,
    experiment_name: str,
    project_id: str,
    region: str,
    endpoint_name: str,
    test_size: float = 0.2,
    deployment_threshold: float = 0.8
):
    """Main training pipeline."""
    
    # Extract data
    extract_task = extract_data(query=bq_query)
    
    # Preprocess
    preprocess_task = preprocess_data(
        input_data=extract_task.outputs["output_data"],
        test_size=test_size
    )
    
    # Train
    train_task = train_model(
        train_data=preprocess_task.outputs["train_data"],
        model_params=model_params,
        experiment_name=experiment_name
    )
    
    # Evaluate
    evaluate_task = evaluate_model(
        model=train_task.outputs["model"],
        test_data=preprocess_task.outputs["test_data"],
        target_column=model_params.get("target_column", "target")
    )
    
    # Deploy (conditional)
    deploy_task = deploy_model(
        model=train_task.outputs["model"],
        metrics=evaluate_task.outputs["metrics"],
        project_id=project_id,
        region=region,
        endpoint_name=endpoint_name,
        deployment_threshold=deployment_threshold
    )


# Compile and run pipeline
if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=training_pipeline,
        package_path="training_pipeline.json"
    )
    
    # Submit pipeline job
    aiplatform.init(project=PROJECT_ID, location=REGION)
    
    job = aiplatform.PipelineJob(
        display_name="training-pipeline-run",
        template_path="training_pipeline.json",
        pipeline_root=BUCKET_URI,
        parameter_values={
            "bq_query": "SELECT * FROM `project.dataset.table`",
            "model_params": {
                "target_column": "sales",
                "xgb_params": {
                    "n_estimators": 100,
                    "max_depth": 6,
                    "learning_rate": 0.1
                }
            },
            "experiment_name": "sales_forecasting",
            "project_id": PROJECT_ID,
            "region": REGION,
            "endpoint_name": "sales-prediction-endpoint"
        }
    )
    
    job.submit()
```

### 4.4 Vertex AI CLI Commands

```bash
# Create a training job
gcloud ai custom-jobs create \
    --region=us-central1 \
    --display-name=xgboost-training \
    --worker-pool-spec=machine-type=n1-standard-4,replica-count=1,container-image-uri=us-central1-docker.pkg.dev/${PROJECT_ID}/ml-models/training:latest

# List training jobs
gcloud ai custom-jobs list --region=us-central1

# Create model in Model Registry
gcloud ai models upload \
    --region=us-central1 \
    --display-name=xgboost-sales-model \
    --artifact-uri=gs://${PROJECT_ID}-ml-artifacts/models/xgboost \
    --container-image-uri=us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-2:latest

# Create endpoint
gcloud ai endpoints create \
    --region=us-central1 \
    --display-name=sales-prediction-endpoint

# Deploy model to endpoint
gcloud ai endpoints deploy-model ENDPOINT_ID \
    --region=us-central1 \
    --model=MODEL_ID \
    --display-name=xgboost-deployed \
    --min-replica-count=1 \
    --max-replica-count=5 \
    --traffic-split=0=100

# Get predictions
gcloud ai endpoints predict ENDPOINT_ID \
    --region=us-central1 \
    --json-request=request.json

# List pipelines
gcloud ai pipelines list --region=us-central1

# Submit pipeline job
gcloud ai pipelines jobs submit \
    --region=us-central1 \
    --display-name=training-pipeline-$(date +%Y%m%d-%H%M%S) \
    --template-path=training_pipeline.json \
    --pipeline-root=gs://${PROJECT_ID}-ml-pipelines
```

### 4.5 Vertex AI Feature Store

```python
# src/features/vertex_feature_store.py
from google.cloud import aiplatform
from google.cloud.aiplatform import featurestore

def create_feature_store(project_id: str, region: str):
    """Create Vertex AI Feature Store."""
    aiplatform.init(project=project_id, location=region)
    
    # Create Feature Store
    fs = featurestore.Featurestore.create(
        featurestore_id="sales_feature_store",
        online_store_fixed_node_count=1
    )
    
    # Create Entity Type
    customer_entity = fs.create_entity_type(
        entity_type_id="customer",
        description="Customer entity for sales prediction"
    )
    
    # Create Features
    customer_entity.batch_create_features(
        feature_configs={
            "total_purchases": {
                "value_type": "DOUBLE",
                "description": "Total purchases by customer"
            },
            "avg_order_value": {
                "value_type": "DOUBLE",
                "description": "Average order value"
            },
            "purchase_frequency": {
                "value_type": "DOUBLE",
                "description": "Purchase frequency in days"
            },
            "customer_segment": {
                "value_type": "STRING",
                "description": "Customer segment"
            }
        }
    )
    
    return fs


def ingest_features(feature_store_id: str, entity_type_id: str, gcs_uri: str):
    """Ingest features from GCS."""
    aiplatform.init(project=PROJECT_ID, location=REGION)
    
    fs = featurestore.Featurestore(featurestore_name=feature_store_id)
    entity_type = fs.get_entity_type(entity_type_id=entity_type_id)
    
    entity_type.ingest_from_gcs(
        feature_ids=["total_purchases", "avg_order_value", "purchase_frequency", "customer_segment"],
        feature_time="feature_timestamp",
        entity_id_field="customer_id",
        gcs_source_uris=[gcs_uri],
        gcs_source_type="avro"
    )


def serve_features(feature_store_id: str, entity_type_id: str, entity_ids: list):
    """Serve features online."""
    aiplatform.init(project=PROJECT_ID, location=REGION)
    
    fs = featurestore.Featurestore(featurestore_name=feature_store_id)
    entity_type = fs.get_entity_type(entity_type_id=entity_type_id)
    
    return entity_type.read(entity_ids=entity_ids)
```

---

## 5. MLOps on Amazon Web Services (AWS)

### 5.1 Prerequisites & Setup

```bash
# Install AWS CLI v2
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
sudo ./aws/install

# Configure AWS credentials
aws configure
# Enter: AWS Access Key ID, Secret Access Key, Region, Output format

# Install AWS SAM CLI (for serverless)
pip install aws-sam-cli

# Install eksctl for EKS
curl --silent --location "https://github.com/weaveworks/eksctl/releases/latest/download/eksctl_$(uname -s)_amd64.tar.gz" | tar xz -C /tmp
sudo mv /tmp/eksctl /usr/local/bin

# Create S3 buckets
aws s3 mb s3://your-project-ml-data --region us-east-1
aws s3 mb s3://your-project-ml-artifacts --region us-east-1
aws s3 mb s3://your-project-sagemaker --region us-east-1

# Create ECR repository
aws ecr create-repository \
    --repository-name ml-models \
    --region us-east-1
```

### 5.2 SageMaker Training Pipeline

```python
# pipelines/sagemaker_training_pipeline.py
import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep, CreateModelStep
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.parameters import ParameterInteger, ParameterFloat, ParameterString
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.xgboost import XGBoost, XGBoostModel
from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
import boto3
import os

# Initialize SageMaker session
sagemaker_session = sagemaker.Session()
region = boto3.Session().region_name
role = sagemaker.get_execution_role()
bucket = sagemaker_session.default_bucket()

# Pipeline parameters
instance_type = ParameterString(name="TrainingInstanceType", default_value="ml.m5.xlarge")
instance_count = ParameterInteger(name="TrainingInstanceCount", default_value=1)
model_approval_status = ParameterString(name="ModelApprovalStatus", default_value="PendingManualApproval")
min_accuracy = ParameterFloat(name="MinAccuracy", default_value=0.8)


# Processing step - Data preparation
sklearn_processor = SKLearnProcessor(
    framework_version="1.2-1",
    role=role,
    instance_type="ml.m5.large",
    instance_count=1,
    sagemaker_session=sagemaker_session
)

processing_step = ProcessingStep(
    name="PreprocessData",
    processor=sklearn_processor,
    inputs=[
        sagemaker.processing.ProcessingInput(
            source=f"s3://{bucket}/data/raw/",
            destination="/opt/ml/processing/input"
        )
    ],
    outputs=[
        sagemaker.processing.ProcessingOutput(
            output_name="train",
            source="/opt/ml/processing/output/train",
            destination=f"s3://{bucket}/data/processed/train"
        ),
        sagemaker.processing.ProcessingOutput(
            output_name="test",
            source="/opt/ml/processing/output/test",
            destination=f"s3://{bucket}/data/processed/test"
        )
    ],
    code="src/data/preprocessing.py"
)


# Training step
xgboost_estimator = XGBoost(
    entry_point="src/models/train.py",
    framework_version="1.7-1",
    instance_type=instance_type,
    instance_count=instance_count,
    role=role,
    sagemaker_session=sagemaker_session,
    hyperparameters={
        "max_depth": 6,
        "n_estimators": 100,
        "learning_rate": 0.1,
        "objective": "reg:squarederror"
    },
    output_path=f"s3://{bucket}/models/",
    enable_sagemaker_metrics=True,
    metric_definitions=[
        {"Name": "train:rmse", "Regex": "train-rmse:([0-9\\.]+)"},
        {"Name": "validation:rmse", "Regex": "validation-rmse:([0-9\\.]+)"}
    ]
)

training_step = TrainingStep(
    name="TrainModel",
    estimator=xgboost_estimator,
    inputs={
        "train": TrainingInput(
            s3_data=processing_step.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri,
            content_type="text/csv"
        ),
        "validation": TrainingInput(
            s3_data=processing_step.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri,
            content_type="text/csv"
        )
    }
)


# Evaluation step
evaluation_processor = SKLearnProcessor(
    framework_version="1.2-1",
    role=role,
    instance_type="ml.m5.large",
    instance_count=1,
    sagemaker_session=sagemaker_session
)

evaluation_step = ProcessingStep(
    name="EvaluateModel",
    processor=evaluation_processor,
    inputs=[
        sagemaker.processing.ProcessingInput(
            source=training_step.properties.ModelArtifacts.S3ModelArtifacts,
            destination="/opt/ml/processing/model"
        ),
        sagemaker.processing.ProcessingInput(
            source=processing_step.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri,
            destination="/opt/ml/processing/test"
        )
    ],
    outputs=[
        sagemaker.processing.ProcessingOutput(
            output_name="evaluation",
            source="/opt/ml/processing/evaluation",
            destination=f"s3://{bucket}/evaluation/"
        )
    ],
    code="src/models/evaluate.py",
    property_files=[
        sagemaker.workflow.properties.PropertyFile(
            name="EvaluationReport",
            output_name="evaluation",
            path="evaluation.json"
        )
    ]
)


# Model metrics
model_metrics = ModelMetrics(
    model_statistics=MetricsSource(
        s3_uri=f"s3://{bucket}/evaluation/evaluation.json",
        content_type="application/json"
    )
)


# Register model step
register_step = RegisterModel(
    name="RegisterModel",
    estimator=xgboost_estimator,
    model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
    content_types=["application/json"],
    response_types=["application/json"],
    inference_instances=["ml.m5.large", "ml.m5.xlarge"],
    transform_instances=["ml.m5.xlarge"],
    model_package_group_name="SalesPredictionModels",
    approval_status=model_approval_status,
    model_metrics=model_metrics
)


# Conditional step - only register if accuracy meets threshold
condition = ConditionGreaterThanOrEqualTo(
    left=JsonGet(
        step_name=evaluation_step.name,
        property_file="EvaluationReport",
        json_path="metrics.r2"
    ),
    right=min_accuracy
)

condition_step = ConditionStep(
    name="CheckAccuracy",
    conditions=[condition],
    if_steps=[register_step],
    else_steps=[]
)


# Create pipeline
pipeline = Pipeline(
    name="SalesPredictionPipeline",
    parameters=[
        instance_type,
        instance_count,
        model_approval_status,
        min_accuracy
    ],
    steps=[processing_step, training_step, evaluation_step, condition_step],
    sagemaker_session=sagemaker_session
)


if __name__ == "__main__":
    # Create/Update pipeline
    pipeline.upsert(role_arn=role)
    
    # Start execution
    execution = pipeline.start()
    print(f"Pipeline execution started: {execution.arn}")
```

### 5.3 SageMaker Model Registry & Deployment

```python
# src/serving/sagemaker_deploy.py
import boto3
import sagemaker
from sagemaker import ModelPackage
from sagemaker.model_monitor import DataCaptureConfig

def deploy_model_from_registry(
    model_package_group_name: str,
    endpoint_name: str,
    instance_type: str = "ml.m5.large",
    instance_count: int = 1
):
    """Deploy latest approved model from Model Registry."""
    sm_client = boto3.client("sagemaker")
    
    # Get latest approved model
    response = sm_client.list_model_packages(
        ModelPackageGroupName=model_package_group_name,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1
    )
    
    if not response["ModelPackageSummaryList"]:
        raise ValueError("No approved models found in registry")
    
    model_package_arn = response["ModelPackageSummaryList"][0]["ModelPackageArn"]
    
    # Create model from package
    model = ModelPackage(
        role=sagemaker.get_execution_role(),
        model_package_arn=model_package_arn,
        sagemaker_session=sagemaker.Session()
    )
    
    # Data capture config for monitoring
    data_capture_config = DataCaptureConfig(
        enable_capture=True,
        sampling_percentage=100,
        destination_s3_uri=f"s3://{sagemaker.Session().default_bucket()}/data-capture/{endpoint_name}",
        capture_options=["Input", "Output"],
        csv_content_types=["text/csv"],
        json_content_types=["application/json"]
    )
    
    # Deploy with auto-scaling
    predictor = model.deploy(
        initial_instance_count=instance_count,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
        data_capture_config=data_capture_config,
        wait=True
    )
    
    # Configure auto-scaling
    client = boto3.client("application-autoscaling")
    
    resource_id = f"endpoint/{endpoint_name}/variant/AllTraffic"
    
    # Register scalable target
    client.register_scalable_target(
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        MinCapacity=1,
        MaxCapacity=10
    )
    
    # Create scaling policy
    client.put_scaling_policy(
        PolicyName=f"{endpoint_name}-scaling-policy",
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": 70.0,
            "PredefinedMetricSpecification": {
                "PredefinedMetricType": "SageMakerVariantInvocationsPerInstance"
            },
            "ScaleInCooldown": 300,
            "ScaleOutCooldown": 60
        }
    )
    
    return predictor


def blue_green_deployment(
    model_package_arn: str,
    endpoint_name: str,
    instance_type: str = "ml.m5.large"
):
    """Perform blue-green deployment."""
    sm_client = boto3.client("sagemaker")
    
    # Create new model
    model_name = f"model-{endpoint_name}-new"
    sm_client.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "ModelPackageName": model_package_arn
        },
        ExecutionRoleArn=sagemaker.get_execution_role()
    )
    
    # Create new endpoint config
    new_config_name = f"{endpoint_name}-config-new"
    sm_client.create_endpoint_config(
        EndpointConfigName=new_config_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "InstanceType": instance_type,
            "InitialInstanceCount": 1,
            "InitialVariantWeight": 1.0
        }]
    )
    
    # Update endpoint with blue-green deployment
    sm_client.update_endpoint(
        EndpointName=endpoint_name,
        EndpointConfigName=new_config_name,
        DeploymentConfig={
            "BlueGreenUpdatePolicy": {
                "TrafficRoutingConfiguration": {
                    "Type": "LINEAR",
                    "LinearStepSize": {
                        "Type": "INSTANCE_COUNT",
                        "Value": 1
                    },
                    "WaitIntervalInSeconds": 300
                },
                "TerminationWaitInSeconds": 300,
                "MaximumExecutionTimeoutInSeconds": 3600
            },
            "AutoRollbackConfiguration": {
                "Alarms": [
                    {"AlarmName": f"{endpoint_name}-error-alarm"}
                ]
            }
        }
    )
```

### 5.4 AWS CLI Commands

```bash
# SageMaker Training
aws sagemaker create-training-job \
    --training-job-name xgboost-training-$(date +%Y%m%d%H%M%S) \
    --algorithm-specification TrainingImage=683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1,TrainingInputMode=File \
    --role-arn arn:aws:iam::ACCOUNT_ID:role/SageMakerRole \
    --input-data-config '[{"ChannelName":"train","DataSource":{"S3DataSource":{"S3DataType":"S3Prefix","S3Uri":"s3://bucket/train/","S3DataDistributionType":"FullyReplicated"}}}]' \
    --output-data-config S3OutputPath=s3://bucket/output/ \
    --resource-config InstanceType=ml.m5.xlarge,InstanceCount=1,VolumeSizeInGB=50 \
    --stopping-condition MaxRuntimeInSeconds=3600 \
    --hyper-parameters '{"max_depth":"6","n_estimators":"100"}'

# List training jobs
aws sagemaker list-training-jobs --sort-by CreationTime --sort-order Descending

# Create model
aws sagemaker create-model \
    --model-name xgboost-model-v1 \
    --primary-container Image=683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1,ModelDataUrl=s3://bucket/output/model.tar.gz \
    --execution-role-arn arn:aws:iam::ACCOUNT_ID:role/SageMakerRole

# Create endpoint configuration
aws sagemaker create-endpoint-config \
    --endpoint-config-name xgboost-endpoint-config \
    --production-variants VariantName=AllTraffic,ModelName=xgboost-model-v1,InstanceType=ml.m5.large,InitialInstanceCount=1,InitialVariantWeight=1.0

# Create endpoint
aws sagemaker create-endpoint \
    --endpoint-name xgboost-endpoint \
    --endpoint-config-name xgboost-endpoint-config

# Invoke endpoint
aws sagemaker-runtime invoke-endpoint \
    --endpoint-name xgboost-endpoint \
    --body '{"features": [1.0, 2.0, 3.0]}' \
    --content-type application/json \
    output.json

# Register model package
aws sagemaker create-model-package \
    --model-package-group-name SalesPredictionModels \
    --inference-specification '{"Containers":[{"Image":"IMAGE_URI","ModelDataUrl":"s3://bucket/model.tar.gz"}],"SupportedTransformInstanceTypes":["ml.m5.large"],"SupportedRealtimeInferenceInstanceTypes":["ml.m5.large"],"SupportedContentTypes":["application/json"],"SupportedResponseMIMETypes":["application/json"]}'

# Approve model package
aws sagemaker update-model-package \
    --model-package-arn arn:aws:sagemaker:us-east-1:ACCOUNT_ID:model-package/SalesPredictionModels/1 \
    --model-approval-status Approved

# Create pipeline
aws sagemaker create-pipeline \
    --pipeline-name SalesPredictionPipeline \
    --pipeline-definition file://pipeline_definition.json \
    --role-arn arn:aws:iam::ACCOUNT_ID:role/SageMakerRole

# Start pipeline execution
aws sagemaker start-pipeline-execution \
    --pipeline-name SalesPredictionPipeline \
    --pipeline-parameters '[{"Name":"TrainingInstanceType","Value":"ml.m5.xlarge"}]'

# ECR commands
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com

docker tag ml-model:latest ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/ml-models:latest
docker push ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/ml-models:latest
```

### 5.5 SageMaker Feature Store

```python
# src/features/sagemaker_feature_store.py
import sagemaker
from sagemaker.feature_store.feature_group import FeatureGroup
from sagemaker.feature_store.feature_definition import FeatureDefinition, FeatureTypeEnum
import pandas as pd
import time

def create_feature_group(
    feature_group_name: str,
    record_identifier: str,
    event_time_feature: str,
    feature_definitions: list
):
    """Create SageMaker Feature Store feature group."""
    sagemaker_session = sagemaker.Session()
    role = sagemaker.get_execution_role()
    bucket = sagemaker_session.default_bucket()
    
    feature_group = FeatureGroup(
        name=feature_group_name,
        sagemaker_session=sagemaker_session
    )
    
    feature_group.load_feature_definitions(data_frame=pd.DataFrame(feature_definitions))
    
    feature_group.create(
        s3_uri=f"s3://{bucket}/feature-store/{feature_group_name}",
        record_identifier_name=record_identifier,
        event_time_feature_name=event_time_feature,
        role_arn=role,
        enable_online_store=True
    )
    
    # Wait for feature group to be created
    while True:
        status = feature_group.describe().get("FeatureGroupStatus")
        if status == "Created":
            break
        elif status == "CreateFailed":
            raise RuntimeError("Feature group creation failed")
        time.sleep(5)
    
    return feature_group


def ingest_features(feature_group: FeatureGroup, df: pd.DataFrame):
    """Ingest features into feature group."""
    feature_group.ingest(data_frame=df, max_workers=4, wait=True)


def get_online_features(feature_group_name: str, record_ids: list):
    """Get features from online store."""
    sagemaker_session = sagemaker.Session()
    feature_group = FeatureGroup(
        name=feature_group_name,
        sagemaker_session=sagemaker_session
    )
    
    records = []
    for record_id in record_ids:
        record = feature_group.get_record(record_identifier_value_as_string=str(record_id))
        records.append(record)
    
    return pd.DataFrame(records)


def run_athena_query(feature_group_name: str, query: str):
    """Query offline feature store with Athena."""
    import boto3
    
    athena = boto3.client("athena")
    sagemaker_session = sagemaker.Session()
    bucket = sagemaker_session.default_bucket()
    
    response = athena.start_query_execution(
        QueryString=query,
        QueryExecutionContext={"Database": "sagemaker_featurestore"},
        ResultConfiguration={"OutputLocation": f"s3://{bucket}/athena-results/"}
    )
    
    query_execution_id = response["QueryExecutionId"]
    
    # Wait for query completion
    while True:
        status = athena.get_query_execution(QueryExecutionId=query_execution_id)
        state = status["QueryExecution"]["Status"]["State"]
        if state in ["SUCCEEDED", "FAILED", "CANCELLED"]:
            break
        time.sleep(2)
    
    if state == "SUCCEEDED":
        results = athena.get_query_results(QueryExecutionId=query_execution_id)
        return results
    else:
        raise RuntimeError(f"Query failed with state: {state}")
```

---

## 6. MLOps on Microsoft Azure

### 6.1 Prerequisites & Setup

```bash
# Install Azure CLI
curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash

# Login to Azure
az login

# Set subscription
az account set --subscription "Your-Subscription-ID"

# Install Azure ML CLI extension
az extension add -n ml

# Create resource group
az group create --name ml-rg --location eastus

# Create Azure ML workspace
az ml workspace create \
    --name ml-workspace \
    --resource-group ml-rg \
    --location eastus

# Create storage account
az storage account create \
    --name mlstorageaccount \
    --resource-group ml-rg \
    --location eastus \
    --sku Standard_LRS

# Create container registry
az acr create \
    --name mlcontainerregistry \
    --resource-group ml-rg \
    --sku Basic \
    --admin-enabled true

# Create compute cluster
az ml compute create \
    --name cpu-cluster \
    --resource-group ml-rg \
    --workspace-name ml-workspace \
    --type AmlCompute \
    --size Standard_DS3_v2 \
    --min-instances 0 \
    --max-instances 4
```

### 6.2 Azure ML Training Pipeline

```python
# pipelines/azure_ml_pipeline.py
from azure.ai.ml import MLClient, Input, Output
from azure.ai.ml.dsl import pipeline
from azure.ai.ml.entities import (
    Environment, 
    CommandComponent,
    Model,
    ManagedOnlineEndpoint,
    ManagedOnlineDeployment
)
from azure.identity import DefaultAzureCredential
import os

# Initialize ML client
credential = DefaultAzureCredential()
ml_client = MLClient(
    credential=credential,
    subscription_id=os.getenv("AZURE_SUBSCRIPTION_ID"),
    resource_group_name="ml-rg",
    workspace_name="ml-workspace"
)

# Create environment
env = Environment(
    name="xgboost-training-env",
    conda_file="infrastructure/conda_env.yml",
    image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest"
)

# Define preprocessing component
preprocess_component = CommandComponent(
    name="preprocess_data",
    display_name="Preprocess Data",
    description="Preprocess and split data",
    inputs={
        "raw_data": Input(type="uri_folder"),
        "test_size": Input(type="number", default=0.2)
    },
    outputs={
        "train_data": Output(type="uri_folder"),
        "test_data": Output(type="uri_folder")
    },
    code="./src/data/",
    command="python preprocessing.py --input ${{inputs.raw_data}} --test-size ${{inputs.test_size}} --train-output ${{outputs.train_data}} --test-output ${{outputs.test_data}}",
    environment=env
)

# Define training component
train_component = CommandComponent(
    name="train_model",
    display_name="Train XGBoost Model",
    inputs={
        "train_data": Input(type="uri_folder"),
        "n_estimators": Input(type="integer", default=100),
        "max_depth": Input(type="integer", default=6),
        "learning_rate": Input(type="number", default=0.1)
    },
    outputs={
        "model": Output(type="mlflow_model"),
        "metrics": Output(type="uri_file")
    },
    code="./src/models/",
    command="""python train.py \
        --train-data ${{inputs.train_data}} \
        --n-estimators ${{inputs.n_estimators}} \
        --max-depth ${{inputs.max_depth}} \
        --learning-rate ${{inputs.learning_rate}} \
        --model-output ${{outputs.model}} \
        --metrics-output ${{outputs.metrics}}""",
    environment=env
)

# Define evaluation component
evaluate_component = CommandComponent(
    name="evaluate_model",
    display_name="Evaluate Model",
    inputs={
        "model": Input(type="mlflow_model"),
        "test_data": Input(type="uri_folder")
    },
    outputs={
        "evaluation_results": Output(type="uri_folder")
    },
    code="./src/models/",
    command="python evaluate.py --model ${{inputs.model}} --test-data ${{inputs.test_data}} --output ${{outputs.evaluation_results}}",
    environment=env
)

# Define register component
register_component = CommandComponent(
    name="register_model",
    display_name="Register Model",
    inputs={
        "model": Input(type="mlflow_model"),
        "evaluation_results": Input(type="uri_folder"),
        "model_name": Input(type="string"),
        "min_accuracy": Input(type="number", default=0.8)
    },
    code="./src/models/",
    command="python register.py --model ${{inputs.model}} --eval-results ${{inputs.evaluation_results}} --model-name ${{inputs.model_name}} --min-accuracy ${{inputs.min_accuracy}}",
    environment=env
)


@pipeline(
    display_name="XGBoost Training Pipeline",
    description="End-to-end ML training pipeline"
)
def training_pipeline(
    raw_data: Input,
    test_size: float = 0.2,
    n_estimators: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    model_name: str = "xgboost-sales-model",
    min_accuracy: float = 0.8
):
    # Preprocessing
    preprocess_step = preprocess_component(
        raw_data=raw_data,
        test_size=test_size
    )
    
    # Training
    train_step = train_component(
        train_data=preprocess_step.outputs.train_data,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate
    )
    
    # Evaluation
    evaluate_step = evaluate_component(
        model=train_step.outputs.model,
        test_data=preprocess_step.outputs.test_data
    )
    
    # Register (conditional based on accuracy)
    register_step = register_component(
        model=train_step.outputs.model,
        evaluation_results=evaluate_step.outputs.evaluation_results,
        model_name=model_name,
        min_accuracy=min_accuracy
    )
    
    return {
        "model": train_step.outputs.model,
        "metrics": train_step.outputs.metrics,
        "evaluation_results": evaluate_step.outputs.evaluation_results
    }


if __name__ == "__main__":
    # Create pipeline
    pipeline_job = training_pipeline(
        raw_data=Input(
            type="uri_folder",
            path="azureml://datastores/workspaceblobstore/paths/data/raw/"
        )
    )
    
    # Configure pipeline
    pipeline_job.settings.default_compute = "cpu-cluster"
    pipeline_job.settings.default_datastore = "workspaceblobstore"
    
    # Submit pipeline
    job = ml_client.jobs.create_or_update(pipeline_job)
    print(f"Pipeline submitted: {job.name}")
```

### 6.3 Azure ML Deployment

```python
# src/serving/azure_deploy.py
from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    ManagedOnlineEndpoint,
    ManagedOnlineDeployment,
    Model,
    Environment,
    CodeConfiguration,
    OnlineRequestSettings
)
from azure.identity import DefaultAzureCredential
import os

credential = DefaultAzureCredential()
ml_client = MLClient(
    credential=credential,
    subscription_id=os.getenv("AZURE_SUBSCRIPTION_ID"),
    resource_group_name="ml-rg",
    workspace_name="ml-workspace"
)


def deploy_model(
    model_name: str,
    model_version: str,
    endpoint_name: str,
    deployment_name: str,
    instance_type: str = "Standard_DS2_v2",
    instance_count: int = 1
):
    """Deploy model to managed online endpoint."""
    
    # Create endpoint
    endpoint = ManagedOnlineEndpoint(
        name=endpoint_name,
        description="Sales prediction endpoint",
        auth_mode="key"
    )
    
    try:
        ml_client.online_endpoints.begin_create_or_update(endpoint).result()
    except Exception as e:
        print(f"Endpoint may already exist: {e}")
    
    # Get model
    model = ml_client.models.get(name=model_name, version=model_version)
    
    # Create environment
    env = Environment(
        name="xgboost-inference-env",
        conda_file="infrastructure/conda_inference.yml",
        image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest"
    )
    
    # Create deployment
    deployment = ManagedOnlineDeployment(
        name=deployment_name,
        endpoint_name=endpoint_name,
        model=model,
        environment=env,
        code_configuration=CodeConfiguration(
            code="./src/serving/",
            scoring_script="score.py"
        ),
        instance_type=instance_type,
        instance_count=instance_count,
        request_settings=OnlineRequestSettings(
            request_timeout_ms=90000,
            max_concurrent_requests_per_instance=10
        )
    )
    
    ml_client.online_deployments.begin_create_or_update(deployment).result()
    
    # Set traffic to 100%
    endpoint.traffic = {deployment_name: 100}
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()
    
    return endpoint


def blue_green_deployment(
    endpoint_name: str,
    new_deployment_name: str,
    model_name: str,
    model_version: str,
    traffic_percentage: int = 10
):
    """Perform blue-green deployment with traffic shifting."""
    
    # Get existing endpoint
    endpoint = ml_client.online_endpoints.get(name=endpoint_name)
    current_deployments = list(endpoint.traffic.keys())
    
    # Create new deployment
    model = ml_client.models.get(name=model_name, version=model_version)
    
    env = Environment(
        name="xgboost-inference-env",
        conda_file="infrastructure/conda_inference.yml",
        image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest"
    )
    
    new_deployment = ManagedOnlineDeployment(
        name=new_deployment_name,
        endpoint_name=endpoint_name,
        model=model,
        environment=env,
        code_configuration=CodeConfiguration(
            code="./src/serving/",
            scoring_script="score.py"
        ),
        instance_type="Standard_DS2_v2",
        instance_count=1
    )
    
    ml_client.online_deployments.begin_create_or_update(new_deployment).result()
    
    # Gradually shift traffic
    if current_deployments:
        old_deployment = current_deployments[0]
        endpoint.traffic = {
            old_deployment: 100 - traffic_percentage,
            new_deployment_name: traffic_percentage
        }
        ml_client.online_endpoints.begin_create_or_update(endpoint).result()
    
    return endpoint


# Scoring script for deployment
"""
# src/serving/score.py
import json
import mlflow
import pandas as pd
import os


def init():
    global model
    model_path = os.path.join(os.getenv("AZUREML_MODEL_DIR"), "model")
    model = mlflow.pyfunc.load_model(model_path)


def run(raw_data):
    try:
        data = json.loads(raw_data)
        df = pd.DataFrame(data["data"])
        predictions = model.predict(df)
        return json.dumps({"predictions": predictions.tolist()})
    except Exception as e:
        return json.dumps({"error": str(e)})
"""
```

### 6.4 Azure CLI Commands

```bash
# Create and run training job
az ml job create \
    --resource-group ml-rg \
    --workspace-name ml-workspace \
    --file jobs/training_job.yml

# List jobs
az ml job list \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# Stream job logs
az ml job stream \
    --name job-name \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# Register model
az ml model create \
    --name xgboost-model \
    --version 1 \
    --path azureml://jobs/job-name/outputs/model \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# List models
az ml model list \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# Create online endpoint
az ml online-endpoint create \
    --name sales-endpoint \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# Create deployment
az ml online-deployment create \
    --name blue \
    --endpoint-name sales-endpoint \
    --model azureml:xgboost-model:1 \
    --instance-type Standard_DS2_v2 \
    --instance-count 1 \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# Update traffic
az ml online-endpoint update \
    --name sales-endpoint \
    --traffic "blue=100" \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# Get endpoint details
az ml online-endpoint show \
    --name sales-endpoint \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# Invoke endpoint
az ml online-endpoint invoke \
    --name sales-endpoint \
    --request-file request.json \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# Create pipeline
az ml job create \
    --file pipelines/training_pipeline.yml \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# Schedule pipeline
az ml schedule create \
    --file schedules/daily_training.yml \
    --resource-group ml-rg \
    --workspace-name ml-workspace

# ACR login and push
az acr login --name mlcontainerregistry
docker tag ml-model:latest mlcontainerregistry.azurecr.io/ml-models:latest
docker push mlcontainerregistry.azurecr.io/ml-models:latest
```

### 6.5 Azure ML Feature Store

```python
# src/features/azure_feature_store.py
from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    FeatureStore,
    FeatureStoreEntity,
    FeatureSet,
    FeatureSetSpecification
)
from azure.identity import DefaultAzureCredential

credential = DefaultAzureCredential()


def create_feature_store(
    subscription_id: str,
    resource_group: str,
    name: str,
    location: str = "eastus"
):
    """Create Azure ML Feature Store."""
    
    ml_client = MLClient(
        credential=credential,
        subscription_id=subscription_id,
        resource_group_name=resource_group
    )
    
    fs = FeatureStore(
        name=name,
        location=location,
        compute_runtime={"spark_runtime_version": "3.3"}
    )
    
    return ml_client.feature_stores.begin_create(fs).result()


def create_feature_entity(
    feature_store_name: str,
    entity_name: str,
    index_columns: list
):
    """Create feature entity."""
    
    fs_client = MLClient(
        credential=credential,
        subscription_id=os.getenv("AZURE_SUBSCRIPTION_ID"),
        resource_group_name="ml-rg",
        workspace_name=feature_store_name
    )
    
    entity = FeatureStoreEntity(
        name=entity_name,
        index_columns=index_columns,
        description=f"Entity for {entity_name}"
    )
    
    return fs_client.feature_store_entities.begin_create_or_update(entity).result()


def create_feature_set(
    feature_store_name: str,
    feature_set_name: str,
    entities: list,
    source_path: str
):
    """Create feature set."""
    
    fs_client = MLClient(
        credential=credential,
        subscription_id=os.getenv("AZURE_SUBSCRIPTION_ID"),
        resource_group_name="ml-rg",
        workspace_name=feature_store_name
    )
    
    feature_set_spec = FeatureSetSpecification(path=source_path)
    
    feature_set = FeatureSet(
        name=feature_set_name,
        entities=entities,
        specification=feature_set_spec,
        description=f"Feature set for {feature_set_name}"
    )
    
    return fs_client.feature_sets.begin_create_or_update(feature_set).result()
```

---

## 7. Kubernetes Deployment

### 7.1 GKE Setup (Google Kubernetes Engine)

```bash
# Create GKE cluster
gcloud container clusters create ml-cluster \
    --zone us-central1-a \
    --num-nodes 3 \
    --machine-type n1-standard-4 \
    --enable-autoscaling \
    --min-nodes 1 \
    --max-nodes 10 \
    --enable-vertical-pod-autoscaling

# Get credentials
gcloud container clusters get-credentials ml-cluster --zone us-central1-a

# Install Istio for service mesh (optional)
curl -L https://istio.io/downloadIstio | sh -
cd istio-*
export PATH=$PWD/bin:$PATH
istioctl install --set profile=production -y
```

### 7.2 EKS Setup (Amazon Elastic Kubernetes Service)

```bash
# Create EKS cluster
eksctl create cluster \
    --name ml-cluster \
    --region us-east-1 \
    --nodegroup-name ml-nodes \
    --node-type m5.xlarge \
    --nodes 3 \
    --nodes-min 1 \
    --nodes-max 10 \
    --managed

# Update kubeconfig
aws eks update-kubeconfig --name ml-cluster --region us-east-1

# Install AWS Load Balancer Controller
eksctl utils associate-iam-oidc-provider --cluster ml-cluster --approve

helm repo add eks https://aws.github.io/eks-charts
helm install aws-load-balancer-controller eks/aws-load-balancer-controller \
    -n kube-system \
    --set clusterName=ml-cluster
```

### 7.3 AKS Setup (Azure Kubernetes Service)

```bash
# Create AKS cluster
az aks create \
    --resource-group ml-rg \
    --name ml-cluster \
    --node-count 3 \
    --node-vm-size Standard_DS3_v2 \
    --enable-cluster-autoscaler \
    --min-count 1 \
    --max-count 10 \
    --enable-addons monitoring \
    --generate-ssh-keys

# Get credentials
az aks get-credentials --resource-group ml-rg --name ml-cluster

# Enable virtual nodes (optional for burst scaling)
az aks enable-addons \
    --resource-group ml-rg \
    --name ml-cluster \
    --addons virtual-node \
    --subnet-name virtual-node-subnet
```

### 7.4 Kubernetes Manifests

```yaml
# infrastructure/kubernetes/namespace.yaml
apiVersion: v1
kind: Namespace
metadata:
  name: ml-serving
  labels:
    istio-injection: enabled
---
# infrastructure/kubernetes/configmap.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: model-serving-config
  namespace: ml-serving
data:
  MODEL_NAME: "xgboost-sales-model"
  LOG_LEVEL: "INFO"
  MLFLOW_TRACKING_URI: "http://mlflow-service:5000"
---
# infrastructure/kubernetes/secret.yaml
apiVersion: v1
kind: Secret
metadata:
  name: model-serving-secrets
  namespace: ml-serving
type: Opaque
stringData:
  AWS_ACCESS_KEY_ID: "your-access-key"
  AWS_SECRET_ACCESS_KEY: "your-secret-key"
---
# infrastructure/kubernetes/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: model-serving
  namespace: ml-serving
  labels:
    app: model-serving
spec:
  replicas: 3
  selector:
    matchLabels:
      app: model-serving
  template:
    metadata:
      labels:
        app: model-serving
      annotations:
        prometheus.io/scrape: "true"
        prometheus.io/port: "8080"
        prometheus.io/path: "/metrics"
    spec:
      serviceAccountName: model-serving-sa
      containers:
        - name: model-serving
          image: us-central1-docker.pkg.dev/PROJECT_ID/ml-models/serving:latest
          imagePullPolicy: Always
          ports:
            - containerPort: 8080
              name: http
              protocol: TCP
          envFrom:
            - configMapRef:
                name: model-serving-config
            - secretRef:
                name: model-serving-secrets
          resources:
            requests:
              cpu: "500m"
              memory: "1Gi"
            limits:
              cpu: "2000m"
              memory: "4Gi"
          livenessProbe:
            httpGet:
              path: /health
              port: 8080
            initialDelaySeconds: 30
            periodSeconds: 10
            timeoutSeconds: 5
            failureThreshold: 3
          readinessProbe:
            httpGet:
              path: /health
              port: 8080
            initialDelaySeconds: 5
            periodSeconds: 5
            timeoutSeconds: 3
            failureThreshold: 3
          volumeMounts:
            - name: model-cache
              mountPath: /app/models
      volumes:
        - name: model-cache
          emptyDir:
            sizeLimit: 5Gi
      affinity:
        podAntiAffinity:
          preferredDuringSchedulingIgnoredDuringExecution:
            - weight: 100
              podAffinityTerm:
                labelSelector:
                  matchExpressions:
                    - key: app
                      operator: In
                      values:
                        - model-serving
                topologyKey: kubernetes.io/hostname
---
# infrastructure/kubernetes/service.yaml
apiVersion: v1
kind: Service
metadata:
  name: model-serving-service
  namespace: ml-serving
  labels:
    app: model-serving
spec:
  type: ClusterIP
  ports:
    - port: 80
      targetPort: 8080
      protocol: TCP
      name: http
  selector:
    app: model-serving
---
# infrastructure/kubernetes/hpa.yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: model-serving-hpa
  namespace: ml-serving
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: model-serving
  minReplicas: 2
  maxReplicas: 20
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
    - type: Resource
      resource:
        name: memory
        target:
          type: Utilization
          averageUtilization: 80
    - type: Pods
      pods:
        metric:
          name: http_requests_per_second
        target:
          type: AverageValue
          averageValue: "100"
  behavior:
    scaleDown:
      stabilizationWindowSeconds: 300
      policies:
        - type: Percent
          value: 10
          periodSeconds: 60
    scaleUp:
      stabilizationWindowSeconds: 0
      policies:
        - type: Percent
          value: 100
          periodSeconds: 15
        - type: Pods
          value: 4
          periodSeconds: 15
      selectPolicy: Max
---
# infrastructure/kubernetes/ingress.yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: model-serving-ingress
  namespace: ml-serving
  annotations:
    kubernetes.io/ingress.class: nginx
    nginx.ingress.kubernetes.io/ssl-redirect: "true"
    nginx.ingress.kubernetes.io/rate-limit: "100"
    nginx.ingress.kubernetes.io/rate-limit-window: "1m"
    cert-manager.io/cluster-issuer: letsencrypt-prod
spec:
  tls:
    - hosts:
        - ml-api.yourdomain.com
      secretName: ml-api-tls
  rules:
    - host: ml-api.yourdomain.com
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: model-serving-service
                port:
                  number: 80
---
# infrastructure/kubernetes/pdb.yaml
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: model-serving-pdb
  namespace: ml-serving
spec:
  minAvailable: 2
  selector:
    matchLabels:
      app: model-serving
```

### 7.5 Helm Chart Structure

```yaml
# infrastructure/helm/model-serving/Chart.yaml
apiVersion: v2
name: model-serving
description: ML Model Serving Helm Chart
type: application
version: 1.0.0
appVersion: "1.0.0"

# infrastructure/helm/model-serving/values.yaml
replicaCount: 3

image:
  repository: us-central1-docker.pkg.dev/PROJECT_ID/ml-models/serving
  pullPolicy: Always
  tag: "latest"

service:
  type: ClusterIP
  port: 80
  targetPort: 8080

ingress:
  enabled: true
  className: nginx
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
  hosts:
    - host: ml-api.yourdomain.com
      paths:
        - path: /
          pathType: Prefix
  tls:
    - secretName: ml-api-tls
      hosts:
        - ml-api.yourdomain.com

resources:
  requests:
    cpu: 500m
    memory: 1Gi
  limits:
    cpu: 2000m
    memory: 4Gi

autoscaling:
  enabled: true
  minReplicas: 2
  maxReplicas: 20
  targetCPUUtilizationPercentage: 70
  targetMemoryUtilizationPercentage: 80

config:
  MODEL_NAME: "xgboost-sales-model"
  LOG_LEVEL: "INFO"
  MLFLOW_TRACKING_URI: "http://mlflow-service:5000"

secrets:
  AWS_ACCESS_KEY_ID: ""
  AWS_SECRET_ACCESS_KEY: ""

monitoring:
  enabled: true
  serviceMonitor:
    enabled: true
    interval: 30s
```

### 7.6 Kubectl Commands

```bash
# Apply all manifests
kubectl apply -f infrastructure/kubernetes/

# Check deployment status
kubectl get deployments -n ml-serving
kubectl get pods -n ml-serving
kubectl get services -n ml-serving

# View logs
kubectl logs -f deployment/model-serving -n ml-serving

# Scale deployment
kubectl scale deployment model-serving --replicas=5 -n ml-serving

# Rolling update
kubectl set image deployment/model-serving model-serving=IMAGE:NEW_TAG -n ml-serving

# Rollback
kubectl rollout undo deployment/model-serving -n ml-serving

# Check HPA status
kubectl get hpa -n ml-serving
kubectl describe hpa model-serving-hpa -n ml-serving

# Port forward for testing
kubectl port-forward service/model-serving-service 8080:80 -n ml-serving

# Execute into pod
kubectl exec -it POD_NAME -n ml-serving -- /bin/bash

# Install with Helm
helm install model-serving ./infrastructure/helm/model-serving -n ml-serving

# Upgrade with Helm
helm upgrade model-serving ./infrastructure/helm/model-serving -n ml-serving --set image.tag=v2.0.0
```

---

## 8. Model Versioning & Registry

### 8.1 MLflow Model Registry

```python
# src/registry/mlflow_registry.py
import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities.model_registry import ModelVersionStatus
import time

client = MlflowClient()


def register_model(run_id: str, model_name: str, artifact_path: str = "model"):
    """Register model from run to registry."""
    model_uri = f"runs:/{run_id}/{artifact_path}"
    
    # Register model
    model_version = mlflow.register_model(model_uri, model_name)
    
    # Wait for registration
    while True:
        model_version = client.get_model_version(
            name=model_name,
            version=model_version.version
        )
        if model_version.status == ModelVersionStatus.READY:
            break
        time.sleep(1)
    
    return model_version


def transition_model_stage(
    model_name: str,
    version: str,
    stage: str,
    archive_existing: bool = True
):
    """Transition model to new stage (Staging, Production, Archived)."""
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=archive_existing
    )


def get_production_model(model_name: str):
    """Get latest production model."""
    return client.get_latest_versions(model_name, stages=["Production"])[0]


def compare_models(model_name: str, version1: str, version2: str):
    """Compare two model versions."""
    v1 = client.get_model_version(model_name, version1)
    v2 = client.get_model_version(model_name, version2)
    
    # Get runs
    run1 = client.get_run(v1.run_id)
    run2 = client.get_run(v2.run_id)
    
    comparison = {
        "version_1": {
            "version": version1,
            "metrics": run1.data.metrics,
            "params": run1.data.params
        },
        "version_2": {
            "version": version2,
            "metrics": run2.data.metrics,
            "params": run2.data.params
        }
    }
    
    return comparison


def set_model_tags(model_name: str, version: str, tags: dict):
    """Set tags on model version."""
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, value)


def create_model_alias(model_name: str, version: str, alias: str):
    """Create alias for model version (MLflow 2.x+)."""
    client.set_registered_model_alias(model_name, alias, version)


def get_model_by_alias(model_name: str, alias: str):
    """Get model version by alias."""
    return client.get_model_version_by_alias(model_name, alias)
```

### 8.2 DVC for Data Versioning

```bash
# Initialize DVC
pip install dvc dvc-s3  # or dvc-gs, dvc-azure
dvc init

# Configure remote storage
dvc remote add -d myremote s3://your-bucket/dvc-storage
dvc remote modify myremote access_key_id YOUR_ACCESS_KEY
dvc remote modify myremote secret_access_key YOUR_SECRET_KEY

# Track data files
dvc add data/raw/training_data.csv
git add data/raw/training_data.csv.dvc data/raw/.gitignore

# Push data to remote
dvc push

# Create data pipeline
dvc run -n preprocess \
    -d src/data/preprocessing.py \
    -d data/raw/training_data.csv \
    -o data/processed/train.parquet \
    -o data/processed/test.parquet \
    python src/data/preprocessing.py

dvc run -n train \
    -d src/models/train.py \
    -d data/processed/train.parquet \
    -o models/model.pkl \
    -M metrics/metrics.json \
    python src/models/train.py

# View pipeline
dvc dag

# Reproduce pipeline
dvc repro

# Create experiment
dvc exp run -n experiment_v1

# Compare experiments
dvc exp show
dvc exp diff exp1 exp2

# Pull specific version
git checkout v1.0.0
dvc checkout
```

```yaml
# dvc.yaml
stages:
  preprocess:
    cmd: python src/data/preprocessing.py
    deps:
      - src/data/preprocessing.py
      - data/raw/training_data.csv
    params:
      - preprocessing.test_size
      - preprocessing.random_state
    outs:
      - data/processed/train.parquet
      - data/processed/test.parquet

  train:
    cmd: python src/models/train.py
    deps:
      - src/models/train.py
      - data/processed/train.parquet
    params:
      - model.n_estimators
      - model.max_depth
      - model.learning_rate
    outs:
      - models/model.pkl
    metrics:
      - metrics/metrics.json:
          cache: false
    plots:
      - plots/feature_importance.csv:
          x: feature
          y: importance

  evaluate:
    cmd: python src/models/evaluate.py
    deps:
      - src/models/evaluate.py
      - models/model.pkl
      - data/processed/test.parquet
    metrics:
      - metrics/evaluation.json:
          cache: false
    plots:
      - plots/confusion_matrix.csv:
          template: confusion
          x: predicted
          y: actual
```

---

## 9. Data Provenance & Lineage

### 9.1 Great Expectations for Data Validation

```python
# src/data/validation.py
import great_expectations as gx
from great_expectations.core.batch import RuntimeBatchRequest
import pandas as pd


def create_data_context():
    """Create Great Expectations data context."""
    context = gx.get_context()
    return context


def create_expectations_suite(context, suite_name: str):
    """Create expectations suite for training data."""
    suite = context.add_expectation_suite(expectation_suite_name=suite_name)
    
    # Add expectations
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(column="customer_id")
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="product_category",
            value_set=["electronics", "clothing", "food", "other"]
        )
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="price",
            min_value=0,
            max_value=10000
        )
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnMeanToBeBetween(
            column="quantity",
            min_value=1,
            max_value=100
        )
    )
    
    context.save_expectation_suite(suite)
    return suite


def validate_data(context, df: pd.DataFrame, suite_name: str):
    """Validate DataFrame against expectations."""
    datasource = context.sources.add_pandas("pandas_source")
    data_asset = datasource.add_dataframe_asset(name="training_data")
    
    batch_request = data_asset.build_batch_request(dataframe=df)
    
    checkpoint = context.add_or_update_checkpoint(
        name="training_data_checkpoint",
        validations=[
            {
                "batch_request": batch_request,
                "expectation_suite_name": suite_name
            }
        ]
    )
    
    result = checkpoint.run()
    return result


def generate_data_docs(context):
    """Generate data documentation."""
    context.build_data_docs()
    context.open_data_docs()
```

### 9.2 Apache Atlas / OpenLineage Integration

```python
# src/lineage/openlineage_integration.py
from openlineage.client import OpenLineageClient
from openlineage.client.run import RunEvent, RunState, Run, Job
from openlineage.client.facet import (
    SqlJobFacet,
    SchemaDatasetFacet,
    SchemaField,
    DataQualityMetricsInputDatasetFacet,
    ColumnMetric
)
from datetime import datetime
import uuid


class LineageTracker:
    def __init__(self, api_url: str, namespace: str):
        self.client = OpenLineageClient(url=api_url)
        self.namespace = namespace
    
    def start_run(self, job_name: str, parent_run_id: str = None):
        """Start a new lineage run."""
        run_id = str(uuid.uuid4())
        
        run = Run(runId=run_id)
        job = Job(namespace=self.namespace, name=job_name)
        
        event = RunEvent(
            eventType=RunState.START,
            eventTime=datetime.utcnow().isoformat() + "Z",
            run=run,
            job=job,
            producer="ml-pipeline"
        )
        
        self.client.emit(event)
        return run_id
    
    def complete_run(
        self,
        run_id: str,
        job_name: str,
        inputs: list,
        outputs: list
    ):
        """Complete lineage run with inputs/outputs."""
        from openlineage.client.run import Dataset
        
        input_datasets = [
            Dataset(
                namespace=self.namespace,
                name=inp["name"],
                facets={
                    "schema": SchemaDatasetFacet(
                        fields=[
                            SchemaField(name=col, type=dtype)
                            for col, dtype in inp.get("schema", {}).items()
                        ]
                    )
                }
            )
            for inp in inputs
        ]
        
        output_datasets = [
            Dataset(
                namespace=self.namespace,
                name=out["name"],
                facets={
                    "schema": SchemaDatasetFacet(
                        fields=[
                            SchemaField(name=col, type=dtype)
                            for col, dtype in out.get("schema", {}).items()
                        ]
                    )
                }
            )
            for out in outputs
        ]
        
        run = Run(runId=run_id)
        job = Job(namespace=self.namespace, name=job_name)
        
        event = RunEvent(
            eventType=RunState.COMPLETE,
            eventTime=datetime.utcnow().isoformat() + "Z",
            run=run,
            job=job,
            inputs=input_datasets,
            outputs=output_datasets,
            producer="ml-pipeline"
        )
        
        self.client.emit(event)
    
    def fail_run(self, run_id: str, job_name: str, error_message: str):
        """Mark run as failed."""
        from openlineage.client.facet import ErrorMessageRunFacet
        
        run = Run(
            runId=run_id,
            facets={
                "errorMessage": ErrorMessageRunFacet(
                    message=error_message,
                    programmingLanguage="python"
                )
            }
        )
        job = Job(namespace=self.namespace, name=job_name)
        
        event = RunEvent(
            eventType=RunState.FAIL,
            eventTime=datetime.utcnow().isoformat() + "Z",
            run=run,
            job=job,
            producer="ml-pipeline"
        )
        
        self.client.emit(event)


# Usage in pipeline
def training_pipeline_with_lineage():
    tracker = LineageTracker(
        api_url="http://openlineage-server:5000",
        namespace="ml-production"
    )
    
    run_id = tracker.start_run("xgboost-training")
    
    try:
        # Training logic here
        # ...
        
        tracker.complete_run(
            run_id=run_id,
            job_name="xgboost-training",
            inputs=[
                {
                    "name": "raw_sales_data",
                    "schema": {"date": "timestamp", "sales": "float", "store_id": "int"}
                }
            ],
            outputs=[
                {
                    "name": "xgboost_model_v1",
                    "schema": {"model_type": "xgboost", "version": "1.0"}
                }
            ]
        )
    except Exception as e:
        tracker.fail_run(run_id, "xgboost-training", str(e))
        raise
```

---

## 10. Drift Detection & Auto-Retraining

### 10.1 Evidently AI for Drift Detection

```python
# src/monitoring/drift_detection.py
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.metrics import (
    DatasetDriftMetric,
    DataDriftTable,
    ColumnDriftMetric,
    DatasetMissingValuesMetric
)
from evidently.test_suite import TestSuite
from evidently.tests import (
    TestNumberOfColumnsWithMissingValues,
    TestNumberOfRowsWithMissingValues,
    TestNumberOfConstantColumns,
    TestNumberOfDuplicatedRows,
    TestNumberOfDuplicatedColumns,
    TestColumnsType,
    TestNumberOfDriftedColumns
)
import pandas as pd
import json
from datetime import datetime


class DriftDetector:
    def __init__(self, reference_data: pd.DataFrame, column_mapping: dict = None):
        self.reference_data = reference_data
        self.column_mapping = ColumnMapping(**column_mapping) if column_mapping else None
    
    def detect_data_drift(self, current_data: pd.DataFrame) -> dict:
        """Detect data drift between reference and current data."""
        report = Report(metrics=[
            DatasetDriftMetric(),
            DataDriftTable(),
            DatasetMissingValuesMetric()
        ])
        
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        result = report.as_dict()
        
        return {
            "drift_detected": result["metrics"][0]["result"]["dataset_drift"],
            "drift_share": result["metrics"][0]["result"]["drift_share"],
            "number_of_drifted_columns": result["metrics"][0]["result"]["number_of_drifted_columns"],
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def get_drift_report(self, current_data: pd.DataFrame, output_path: str = None):
        """Generate comprehensive drift report."""
        report = Report(metrics=[
            DataDriftPreset(),
            DataQualityPreset()
        ])
        
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        if output_path:
            report.save_html(output_path)
        
        return report
    
    def run_drift_tests(self, current_data: pd.DataFrame) -> dict:
        """Run drift tests and return pass/fail status."""
        test_suite = TestSuite(tests=[
            TestNumberOfColumnsWithMissingValues(),
            TestNumberOfRowsWithMissingValues(),
            TestNumberOfConstantColumns(),
            TestNumberOfDuplicatedRows(),
            TestNumberOfDriftedColumns()
        ])
        
        test_suite.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        result = test_suite.as_dict()
        
        return {
            "all_passed": all(test["status"] == "SUCCESS" for test in result["tests"]),
            "tests": result["tests"],
            "timestamp": datetime.utcnow().isoformat()
        }


class PredictionDriftDetector:
    """Detect drift in model predictions."""
    
    def __init__(self, reference_predictions: pd.Series):
        self.reference_predictions = reference_predictions
    
    def detect_prediction_drift(self, current_predictions: pd.Series) -> dict:
        """Detect drift in predictions using PSI."""
        from scipy import stats
        
        # Calculate PSI (Population Stability Index)
        def calculate_psi(reference, current, bins=10):
            ref_hist, bin_edges = np.histogram(reference, bins=bins)
            curr_hist, _ = np.histogram(current, bins=bin_edges)
            
            ref_pct = ref_hist / len(reference)
            curr_pct = curr_hist / len(current)
            
            # Avoid division by zero
            ref_pct = np.where(ref_pct == 0, 0.0001, ref_pct)
            curr_pct = np.where(curr_pct == 0, 0.0001, curr_pct)
            
            psi = np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct))
            return psi
        
        import numpy as np
        psi = calculate_psi(self.reference_predictions, current_predictions)
        
        # PSI interpretation:
        # < 0.1: No significant drift
        # 0.1 - 0.2: Moderate drift
        # > 0.2: Significant drift
        
        return {
            "psi": psi,
            "drift_level": "none" if psi < 0.1 else ("moderate" if psi < 0.2 else "significant"),
            "requires_retraining": psi > 0.2,
            "timestamp": datetime.utcnow().isoformat()
        }


# Monitoring job
def run_drift_monitoring(
    reference_data_path: str,
    current_data_path: str,
    output_path: str,
    threshold: float = 0.3
):
    """Run drift monitoring and trigger retraining if needed."""
    import pandas as pd
    
    reference_df = pd.read_parquet(reference_data_path)
    current_df = pd.read_parquet(current_data_path)
    
    detector = DriftDetector(reference_df)
    drift_result = detector.detect_data_drift(current_df)
    
    # Save results
    with open(f"{output_path}/drift_results.json", 'w') as f:
        json.dump(drift_result, f)
    
    # Generate HTML report
    detector.get_drift_report(current_df, f"{output_path}/drift_report.html")
    
    # Check if retraining needed
    if drift_result["drift_share"] > threshold:
        return {"action": "retrain", "drift_share": drift_result["drift_share"]}
    
    return {"action": "none", "drift_share": drift_result["drift_share"]}
```

### 10.2 Auto-Retraining Pipeline

```python
# pipelines/auto_retrain_pipeline.py
from prefect import flow, task
from prefect.deployments import Deployment
from prefect.server.schemas.schedules import CronSchedule
import pandas as pd
from datetime import datetime, timedelta
import mlflow
from src.monitoring.drift_detection import DriftDetector, run_drift_monitoring


@task
def fetch_reference_data(data_path: str) -> pd.DataFrame:
    """Fetch reference data for drift comparison."""
    return pd.read_parquet(data_path)


@task
def fetch_current_data(start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """Fetch recent production data."""
    # Implement data fetching logic
    from google.cloud import bigquery
    
    client = bigquery.Client()
    query = f"""
        SELECT *
        FROM `project.dataset.inference_data`
        WHERE timestamp BETWEEN '{start_date}' AND '{end_date}'
    """
    return client.query(query).to_dataframe()


@task
def check_drift(reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict:
    """Check for data drift."""
    detector = DriftDetector(reference_data)
    return detector.detect_data_drift(current_data)


@task
def trigger_retraining(drift_result: dict, threshold: float = 0.3) -> bool:
    """Decide whether to trigger retraining."""
    if drift_result["drift_share"] > threshold:
        return True
    return False


@task
def run_training_pipeline(experiment_name: str):
    """Trigger training pipeline."""
    # GCP example
    from google.cloud import aiplatform
    
    aiplatform.init(project="your-project", location="us-central1")
    
    job = aiplatform.PipelineJob(
        display_name=f"auto-retrain-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}",
        template_path="gs://bucket/pipelines/training_pipeline.json",
        pipeline_root="gs://bucket/pipeline-runs/",
        parameter_values={
            "experiment_name": experiment_name,
            "triggered_by": "drift_detection"
        }
    )
    
    job.submit()
    return job.resource_name


@task
def evaluate_new_model(model_uri: str, test_data: pd.DataFrame) -> dict:
    """Evaluate newly trained model."""
    model = mlflow.pyfunc.load_model(model_uri)
    predictions = model.predict(test_data.drop(columns=["target"]))
    
    from sklearn.metrics import mean_squared_error, r2_score
    import numpy as np
    
    return {
        "rmse": np.sqrt(mean_squared_error(test_data["target"], predictions)),
        "r2": r2_score(test_data["target"], predictions)
    }


@task
def compare_with_baseline(new_metrics: dict, baseline_metrics: dict) -> bool:
    """Compare new model with baseline."""
    improvement_threshold = 0.05  # 5% improvement required
    
    if new_metrics["r2"] > baseline_metrics["r2"] * (1 + improvement_threshold):
        return True
    return False


@task
def deploy_model(model_name: str, version: str):
    """Deploy model to production."""
    from mlflow.tracking import MlflowClient
    
    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage="Production",
        archive_existing_versions=True
    )


@task
def send_notification(message: str, channel: str = "slack"):
    """Send notification about retraining."""
    import requests
    
    webhook_url = os.getenv("SLACK_WEBHOOK_URL")
    payload = {"text": message}
    requests.post(webhook_url, json=payload)


@flow(name="auto-retrain-pipeline")
def auto_retrain_flow(
    reference_data_path: str,
    drift_threshold: float = 0.3,
    experiment_name: str = "production_model"
):
    """Main auto-retraining flow."""
    
    # Fetch data
    reference_data = fetch_reference_data(reference_data_path)
    current_data = fetch_current_data(
        start_date=datetime.utcnow() - timedelta(days=7),
        end_date=datetime.utcnow()
    )
    
    # Check drift
    drift_result = check_drift(reference_data, current_data)
    
    # Decide on retraining
    should_retrain = trigger_retraining(drift_result, drift_threshold)
    
    if should_retrain:
        send_notification(f"Drift detected (share: {drift_result['drift_share']:.2f}). Starting retraining...")
        
        # Run training
        job_name = run_training_pipeline(experiment_name)
        
        # Get new model metrics
        new_metrics = evaluate_new_model(
            f"models:/{experiment_name}/latest",
            current_data
        )
        
        # Get baseline metrics
        baseline_model = mlflow.pyfunc.load_model(f"models:/{experiment_name}/Production")
        baseline_metrics = evaluate_new_model(
            f"models:/{experiment_name}/Production",
            current_data
        )
        
        # Compare and deploy
        if compare_with_baseline(new_metrics, baseline_metrics):
            deploy_model(experiment_name, "latest")
            send_notification(f"New model deployed! R2 improved from {baseline_metrics['r2']:.4f} to {new_metrics['r2']:.4f}")
        else:
            send_notification(f"New model not better than baseline. Keeping current production model.")
    else:
        send_notification(f"No significant drift detected (share: {drift_result['drift_share']:.2f}). No retraining needed.")


# Deploy the flow
if __name__ == "__main__":
    deployment = Deployment.build_from_flow(
        flow=auto_retrain_flow,
        name="daily-drift-check",
        schedule=CronSchedule(cron="0 6 * * *"),  # Run daily at 6 AM
        parameters={
            "reference_data_path": "gs://bucket/data/reference/",
            "drift_threshold": 0.3,
            "experiment_name": "xgboost_production"
        }
    )
    deployment.apply()
```

### 10.3 Model Performance Monitoring

```python
# src/monitoring/performance_monitor.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List
import json


class PerformanceMonitor:
    """Monitor model performance in production."""
    
    def __init__(self, model_name: str, baseline_metrics: Dict[str, float]):
        self.model_name = model_name
        self.baseline_metrics = baseline_metrics
        self.alerts = []
    
    def calculate_metrics(
        self,
        predictions: pd.Series,
        actuals: pd.Series
    ) -> Dict[str, float]:
        """Calculate performance metrics."""
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        return {
            "rmse": float(np.sqrt(mean_squared_error(actuals, predictions))),
            "mae": float(mean_absolute_error(actuals, predictions)),
            "r2": float(r2_score(actuals, predictions)),
            "mape": float(np.mean(np.abs((actuals - predictions) / actuals)) * 100)
        }
    
    def check_performance_degradation(
        self,
        current_metrics: Dict[str, float],
        threshold: float = 0.1
    ) -> Dict[str, any]:
        """Check if performance has degraded beyond threshold."""
        degradations = {}
        
        for metric, baseline_value in self.baseline_metrics.items():
            current_value = current_metrics.get(metric)
            if current_value is None:
                continue
            
            if metric in ["rmse", "mae", "mape"]:  # Lower is better
                change = (current_value - baseline_value) / baseline_value
                degraded = change > threshold
            else:  # Higher is better (r2)
                change = (baseline_value - current_value) / baseline_value
                degraded = change > threshold
            
            degradations[metric] = {
                "baseline": baseline_value,
                "current": current_value,
                "change_pct": change * 100,
                "degraded": degraded
            }
        
        return {
            "any_degradation": any(d["degraded"] for d in degradations.values()),
            "metrics": degradations,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def detect_prediction_anomalies(
        self,
        predictions: pd.Series,
        method: str = "iqr"
    ) -> Dict[str, any]:
        """Detect anomalies in predictions."""
        if method == "iqr":
            q1 = predictions.quantile(0.25)
            q3 = predictions.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            anomalies = predictions[(predictions < lower_bound) | (predictions > upper_bound)]
        elif method == "zscore":
            z_scores = np.abs((predictions - predictions.mean()) / predictions.std())
            anomalies = predictions[z_scores > 3]
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return {
            "num_anomalies": len(anomalies),
            "anomaly_rate": len(anomalies) / len(predictions),
            "anomaly_indices": anomalies.index.tolist(),
            "method": method
        }
    
    def generate_monitoring_report(
        self,
        predictions: pd.Series,
        actuals: pd.Series,
        window_days: int = 7
    ) -> Dict:
        """Generate comprehensive monitoring report."""
        current_metrics = self.calculate_metrics(predictions, actuals)
        degradation = self.check_performance_degradation(current_metrics)
        anomalies = self.detect_prediction_anomalies(predictions)
        
        report = {
            "model_name": self.model_name,
            "report_period": f"Last {window_days} days",
            "generated_at": datetime.utcnow().isoformat(),
            "metrics": current_metrics,
            "baseline_comparison": degradation,
            "prediction_anomalies": anomalies,
            "recommendation": self._generate_recommendation(degradation, anomalies)
        }
        
        return report
    
    def _generate_recommendation(
        self,
        degradation: Dict,
        anomalies: Dict
    ) -> str:
        """Generate recommendation based on monitoring results."""
        if degradation["any_degradation"]:
            return "RETRAIN_RECOMMENDED: Model performance has degraded significantly."
        elif anomalies["anomaly_rate"] > 0.05:
            return "INVESTIGATE: High rate of anomalous predictions detected."
        else:
            return "HEALTHY: Model performing within expected parameters."
```

---

## 11. CI/CD Pipelines

### 11.1 GitHub Actions Workflow

```yaml
# .github/workflows/ml-ci-cd.yml
name: ML CI/CD Pipeline

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

env:
  PYTHON_VERSION: "3.10"
  PROJECT_ID: ${{ secrets.GCP_PROJECT_ID }}
  REGION: us-central1

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}
          cache: 'pip'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install -r requirements-dev.txt
      
      - name: Run linting
        run: |
          flake8 src/ tests/
          black --check src/ tests/
          isort --check-only src/ tests/
      
      - name: Run type checking
        run: mypy src/
      
      - name: Run unit tests
        run: pytest tests/unit/ -v --cov=src --cov-report=xml
      
      - name: Upload coverage
        uses: codecov/codecov-action@v3
        with:
          file: ./coverage.xml

  integration-test:
    needs: test
    runs-on: ubuntu-latest
    services:
      postgres:
        image: postgres:15
        env:
          POSTGRES_USER: test
          POSTGRES_PASSWORD: test
          POSTGRES_DB: test
        ports:
          - 5432:5432
    steps:
      - uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: ${{ env.PYTHON_VERSION }}
      
      - name: Install dependencies
        run: pip install -r requirements.txt -r requirements-dev.txt
      
      - name: Run integration tests
        run: pytest tests/integration/ -v
        env:
          DATABASE_URL: postgresql://test:test@localhost:5432/test

  build-and-push:
    needs: [test, integration-test]
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3
      
      - name: Authenticate to Google Cloud
        uses: google-github-actions/auth@v2
        with:
          credentials_json: ${{ secrets.GCP_SA_KEY }}
      
      - name: Configure Docker for GCR
        run: gcloud auth configure-docker ${{ env.REGION }}-docker.pkg.dev
      
      - name: Build and push training image
        uses: docker/build-push-action@v5
        with:
          context: .
          file: ./Dockerfile.training
          push: true
          tags: |
            ${{ env.REGION }}-docker.pkg.dev/${{ env.PROJECT_ID }}/ml-models/training:${{ github.sha }}
            ${{ env.REGION }}-docker.pkg.dev/${{ env.PROJECT_ID }}/ml-models/training:latest
          cache-from: type=gha
          cache-to: type=gha,mode=max
      
      - name: Build and push serving image
        uses: docker/build-push-action@v5
        with:
          context: .
          file: ./Dockerfile
          push: true
          tags: |
            ${{ env.REGION }}-docker.pkg.dev/${{ env.PROJECT_ID }}/ml-models/serving:${{ github.sha }}
            ${{ env.REGION }}-docker.pkg.dev/${{ env.PROJECT_ID }}/ml-models/serving:latest

  deploy-staging:
    needs: build-and-push
    runs-on: ubuntu-latest
    environment: staging
    steps:
      - uses: actions/checkout@v4
      
      - name: Authenticate to Google Cloud
        uses: google-github-actions/auth@v2
        with:
          credentials_json: ${{ secrets.GCP_SA_KEY }}
      
      - name: Set up GKE credentials
        uses: google-github-actions/get-gke-credentials@v2
        with:
          cluster_name: ml-cluster-staging
          location: ${{ env.REGION }}
      
      - name: Deploy to staging
        run: |
          helm upgrade --install model-serving ./infrastructure/helm/model-serving \
            --namespace ml-serving-staging \
            --create-namespace \
            --set image.tag=${{ github.sha }} \
            --set ingress.hosts[0].host=staging-ml-api.yourdomain.com \
            --values ./infrastructure/helm/model-serving/values-staging.yaml \
            --wait
      
      - name: Run smoke tests
        run: |
          kubectl wait --for=condition=ready pod -l app=model-serving -n ml-serving-staging --timeout=300s
          curl -f https://staging-ml-api.yourdomain.com/health

  deploy-production:
    needs: deploy-staging
    runs-on: ubuntu-latest
    environment: production
    steps:
      - uses: actions/checkout@v4
      
      - name: Authenticate to Google Cloud
        uses: google-github-actions/auth@v2
        with:
          credentials_json: ${{ secrets.GCP_SA_KEY }}
      
      - name: Set up GKE credentials
        uses: google-github-actions/get-gke-credentials@v2
        with:
          cluster_name: ml-cluster-production
          location: ${{ env.REGION }}
      
      - name: Deploy to production (canary)
        run: |
          helm upgrade --install model-serving ./infrastructure/helm/model-serving \
            --namespace ml-serving-production \
            --set image.tag=${{ github.sha }} \
            --set replicaCount=1 \
            --set canary.enabled=true \
            --set canary.weight=10 \
            --values ./infrastructure/helm/model-serving/values-production.yaml \
            --wait
      
      - name: Run production smoke tests
        run: |
          sleep 60
          # Check error rate
          ERROR_RATE=$(curl -s "http://prometheus:9090/api/v1/query?query=rate(http_requests_total{status=~'5..'}[5m])" | jq '.data.result[0].value[1]')
          if (( $(echo "$ERROR_RATE > 0.01" | bc -l) )); then
            echo "Error rate too high, rolling back"
            helm rollback model-serving -n ml-serving-production
            exit 1
          fi
      
      - name: Complete rollout
        run: |
          helm upgrade --install model-serving ./infrastructure/helm/model-serving \
            --namespace ml-serving-production \
            --set image.tag=${{ github.sha }} \
            --set canary.enabled=false \
            --values ./infrastructure/helm/model-serving/values-production.yaml \
            --wait
```

### 11.2 GitLab CI/CD Pipeline

```yaml
# .gitlab-ci.yml
stages:
  - test
  - build
  - deploy-staging
  - deploy-production

variables:
  PYTHON_VERSION: "3.10"
  DOCKER_TLS_CERTDIR: "/certs"

.python-setup: &python-setup
  image: python:${PYTHON_VERSION}
  before_script:
    - pip install --upgrade pip
    - pip install -r requirements.txt -r requirements-dev.txt

test:unit:
  <<: *python-setup
  stage: test
  script:
    - pytest tests/unit/ -v --cov=src --cov-report=xml
  coverage: '/TOTAL.*\s+(\d+%)$/'
  artifacts:
    reports:
      coverage_report:
        coverage_format: cobertura
        path: coverage.xml

test:integration:
  <<: *python-setup
  stage: test
  services:
    - postgres:15
  variables:
    POSTGRES_DB: test
    POSTGRES_USER: test
    POSTGRES_PASSWORD: test
    DATABASE_URL: postgresql://test:test@postgres:5432/test
  script:
    - pytest tests/integration/ -v

build:docker:
  stage: build
  image: docker:24.0.5
  services:
    - docker:24.0.5-dind
  only:
    - main
  script:
    - docker login -u $CI_REGISTRY_USER -p $CI_REGISTRY_PASSWORD $CI_REGISTRY
    - docker build -t $CI_REGISTRY_IMAGE/serving:$CI_COMMIT_SHA -f Dockerfile .
    - docker build -t $CI_REGISTRY_IMAGE/training:$CI_COMMIT_SHA -f Dockerfile.training .
    - docker push $CI_REGISTRY_IMAGE/serving:$CI_COMMIT_SHA
    - docker push $CI_REGISTRY_IMAGE/training:$CI_COMMIT_SHA

deploy:staging:
  stage: deploy-staging
  image: bitnami/kubectl:latest
  only:
    - main
  environment:
    name: staging
    url: https://staging-ml-api.yourdomain.com
  script:
    - kubectl config use-context staging
    - helm upgrade --install model-serving ./infrastructure/helm/model-serving
        --namespace ml-serving-staging
        --set image.tag=$CI_COMMIT_SHA
        --values ./infrastructure/helm/model-serving/values-staging.yaml

deploy:production:
  stage: deploy-production
  image: bitnami/kubectl:latest
  only:
    - main
  when: manual
  environment:
    name: production
    url: https://ml-api.yourdomain.com
  script:
    - kubectl config use-context production
    - helm upgrade --install model-serving ./infrastructure/helm/model-serving
        --namespace ml-serving-production
        --set image.tag=$CI_COMMIT_SHA
        --values ./infrastructure/helm/model-serving/values-production.yaml
```

---

## 12. Monitoring & Observability

### 12.1 Prometheus Metrics

```python
# src/serving/metrics.py
from prometheus_client import Counter, Histogram, Gauge, Info
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi import Response
import time

# Metrics
REQUEST_COUNT = Counter(
    'model_prediction_requests_total',
    'Total number of prediction requests',
    ['model_name', 'model_version', 'status']
)

REQUEST_LATENCY = Histogram(
    'model_prediction_latency_seconds',
    'Prediction request latency',
    ['model_name', 'model_version'],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)

PREDICTION_VALUES = Histogram(
    'model_prediction_values',
    'Distribution of prediction values',
    ['model_name'],
    buckets=[0, 10, 20, 50, 100, 200, 500, 1000, 5000, 10000]
)

MODEL_LOAD_TIME = Gauge(
    'model_load_time_seconds',
    'Time taken to load model',
    ['model_name', 'model_version']
)

ACTIVE_MODELS = Gauge(
    'model_serving_active_models',
    'Number of models currently loaded'
)

MODEL_INFO = Info(
    'model_serving_info',
    'Information about the model serving service'
)


class MetricsMiddleware:
    """Middleware to collect metrics for each request."""
    
    async def __call__(self, request, call_next):
        start_time = time.time()
        
        response = await call_next(request)
        
        # Record metrics
        latency = time.time() - start_time
        model_name = request.state.model_name if hasattr(request.state, 'model_name') else 'unknown'
        model_version = request.state.model_version if hasattr(request.state, 'model_version') else 'unknown'
        
        REQUEST_COUNT.labels(
            model_name=model_name,
            model_version=model_version,
            status=response.status_code
        ).inc()
        
        REQUEST_LATENCY.labels(
            model_name=model_name,
            model_version=model_version
        ).observe(latency)
        
        return response


def get_metrics():
    """Return metrics in Prometheus format."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


def record_prediction(model_name: str, prediction_value: float):
    """Record prediction value for monitoring."""
    PREDICTION_VALUES.labels(model_name=model_name).observe(prediction_value)
```

### 12.2 Grafana Dashboard Configuration

```json
{
  "dashboard": {
    "title": "ML Model Serving Dashboard",
    "panels": [
      {
        "title": "Request Rate",
        "type": "graph",
        "targets": [
          {
            "expr": "sum(rate(model_prediction_requests_total[5m])) by (model_name)",
            "legendFormat": "{{model_name}}"
          }
        ]
      },
      {
        "title": "Latency P99",
        "type": "graph",
        "targets": [
          {
            "expr": "histogram_quantile(0.99, sum(rate(model_prediction_latency_seconds_bucket[5m])) by (le, model_name))",
            "legendFormat": "{{model_name}} P99"
          }
        ]
      },
      {
        "title": "Error Rate",
        "type": "graph",
        "targets": [
          {
            "expr": "sum(rate(model_prediction_requests_total{status=~'5..'}[5m])) / sum(rate(model_prediction_requests_total[5m]))",
            "legendFormat": "Error Rate"
          }
        ]
      },
      {
        "title": "Prediction Distribution",
        "type": "heatmap",
        "targets": [
          {
            "expr": "sum(rate(model_prediction_values_bucket[5m])) by (le)",
            "legendFormat": "{{le}}"
          }
        ]
      },
      {
        "title": "Active Pods",
        "type": "stat",
        "targets": [
          {
            "expr": "count(kube_pod_status_phase{namespace='ml-serving', phase='Running'})"
          }
        ]
      }
    ]
  }
}
```

### 12.3 Alerting Rules

```yaml
# infrastructure/prometheus/alerts.yml
groups:
  - name: ml-model-alerts
    rules:
      - alert: HighErrorRate
        expr: |
          sum(rate(model_prediction_requests_total{status=~"5.."}[5m])) 
          / sum(rate(model_prediction_requests_total[5m])) > 0.05
        for: 5m
        labels:
          severity: critical
        annotations:
          summary: "High error rate detected"
          description: "Error rate is {{ $value | humanizePercentage }} over the last 5 minutes"

      - alert: HighLatency
        expr: |
          histogram_quantile(0.99, sum(rate(model_prediction_latency_seconds_bucket[5m])) by (le)) > 2
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High prediction latency"
          description: "P99 latency is {{ $value }}s"

      - alert: ModelDriftDetected
        expr: model_drift_score > 0.3
        for: 1h
        labels:
          severity: warning
        annotations:
          summary: "Model drift detected"
          description: "Drift score is {{ $value }}"

      - alert: PredictionAnomalies
        expr: |
          sum(rate(model_prediction_anomalies_total[1h])) 
          / sum(rate(model_prediction_requests_total[1h])) > 0.05
        for: 30m
        labels:
          severity: warning
        annotations:
          summary: "High rate of anomalous predictions"
          description: "Anomaly rate is {{ $value | humanizePercentage }}"

      - alert: LowThroughput
        expr: sum(rate(model_prediction_requests_total[5m])) < 1
        for: 15m
        labels:
          severity: info
        annotations:
          summary: "Low prediction throughput"
          description: "Receiving less than 1 request per second"
```

---

## 13. Security Best Practices

### 13.1 Secret Management

```yaml
# Using External Secrets Operator with AWS Secrets Manager
# infrastructure/kubernetes/external-secret.yaml
apiVersion: external-secrets.io/v1beta1
kind: ExternalSecret
metadata:
  name: model-serving-secrets
  namespace: ml-serving
spec:
  refreshInterval: 1h
  secretStoreRef:
    name: aws-secrets-manager
    kind: ClusterSecretStore
  target:
    name: model-serving-secrets
    creationPolicy: Owner
  data:
    - secretKey: MLFLOW_TRACKING_TOKEN
      remoteRef:
        key: ml-platform/mlflow
        property: tracking_token
    - secretKey: AWS_ACCESS_KEY_ID
      remoteRef:
        key: ml-platform/aws
        property: access_key_id
---
# ClusterSecretStore for AWS
apiVersion: external-secrets.io/v1beta1
kind: ClusterSecretStore
metadata:
  name: aws-secrets-manager
spec:
  provider:
    aws:
      service: SecretsManager
      region: us-east-1
      auth:
        jwt:
          serviceAccountRef:
            name: external-secrets-sa
            namespace: external-secrets
```

### 13.2 Network Policies

```yaml
# infrastructure/kubernetes/network-policy.yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: model-serving-network-policy
  namespace: ml-serving
spec:
  podSelector:
    matchLabels:
      app: model-serving
  policyTypes:
    - Ingress
    - Egress
  ingress:
    - from:
        - namespaceSelector:
            matchLabels:
              name: ingress-nginx
        - podSelector:
            matchLabels:
              app: prometheus
      ports:
        - protocol: TCP
          port: 8080
  egress:
    - to:
        - namespaceSelector:
            matchLabels:
              name: mlflow
      ports:
        - protocol: TCP
          port: 5000
    - to:
        - ipBlock:
            cidr: 0.0.0.0/0
            except:
              - 10.0.0.0/8
              - 172.16.0.0/12
              - 192.168.0.0/16
      ports:
        - protocol: TCP
          port: 443
```

### 13.3 RBAC Configuration

```yaml
# infrastructure/kubernetes/rbac.yaml
apiVersion: v1
kind: ServiceAccount
metadata:
  name: model-serving-sa
  namespace: ml-serving
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: model-serving-role
  namespace: ml-serving
rules:
  - apiGroups: [""]
    resources: ["configmaps", "secrets"]
    verbs: ["get", "list", "watch"]
  - apiGroups: [""]
    resources: ["pods"]
    verbs: ["get", "list"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: model-serving-rolebinding
  namespace: ml-serving
subjects:
  - kind: ServiceAccount
    name: model-serving-sa
    namespace: ml-serving
roleRef:
  kind: Role
  name: model-serving-role
  apiGroup: rbac.authorization.k8s.io
```

---

## Quick Reference: Command Cheatsheet

### Docker
```bash
docker build -t image:tag -f Dockerfile .
docker-compose up -d
docker logs -f container_name
docker exec -it container_name /bin/bash
```

### Kubernetes
```bash
kubectl apply -f manifest.yaml
kubectl get pods -n namespace
kubectl logs -f deployment/name -n namespace
kubectl scale deployment name --replicas=N -n namespace
kubectl rollout restart deployment/name -n namespace
helm install release chart/ -n namespace
helm upgrade release chart/ -n namespace --set key=value
```

### GCP
```bash
gcloud ai custom-jobs create --region=REGION --display-name=NAME
gcloud ai endpoints deploy-model ENDPOINT_ID --model=MODEL_ID
gcloud container clusters get-credentials CLUSTER --zone=ZONE
```

### AWS
```bash
aws sagemaker create-training-job --training-job-name NAME
aws sagemaker create-endpoint --endpoint-name NAME
aws eks update-kubeconfig --name CLUSTER --region REGION
```

### Azure
```bash
az ml job create --file job.yml
az ml online-endpoint create --name NAME
az aks get-credentials --resource-group RG --name CLUSTER
```

### MLflow
```bash
mlflow run . --experiment-name NAME
mlflow models serve -m models:/MODEL/VERSION -p PORT
mlflow deployments create -t sagemaker -m models:/MODEL/VERSION
```

---

## Summary

This guide covers the complete MLOps lifecycle from notebook to production:

1. **Local Development**: Structured project, modular code, configuration management
2. **Containerization**: Docker for training and serving, docker-compose for local stack
3. **Cloud Platforms**: Detailed pipelines for GCP Vertex AI, AWS SageMaker, and Azure ML
4. **Kubernetes**: Deployments, auto-scaling, Helm charts for all three clouds
5. **Model Registry**: MLflow for versioning, DVC for data versioning
6. **Data Lineage**: Great Expectations, OpenLineage integration
7. **Drift Detection**: Evidently AI, auto-retraining pipelines with Prefect
8. **CI/CD**: GitHub Actions and GitLab CI/CD pipelines
9. **Monitoring**: Prometheus metrics, Grafana dashboards, alerting
10. **Security**: Secrets management, network policies, RBAC

Choose the components that fit your organization's needs and scale incrementally from Level 0 to Level 3 MLOps maturity.
