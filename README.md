<div align="center">
  <h1>🚀 Enterprise AutoML Platform</h1>
  <p><b>A fully automated, production-ready system for end-to-end Machine Learning lifecycles.</b></p>
  
  [![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
  [![Celery](https://img.shields.io/badge/celery-%2337814A.svg?style=for-the-badge&logo=celery&logoColor=white)](https://docs.celeryq.dev/en/stable/)
  [![Redis](https://img.shields.io/badge/redis-%23DD0031.svg?style=for-the-badge&logo=redis&logoColor=white)](https://redis.io/)
  [![MLflow](https://img.shields.io/badge/mlflow-%23d9ead3.svg?style=for-the-badge&logo=numpy&logoColor=blue)](https://mlflow.org/)
  [![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
</div>

---

## 📖 Overview
This repository contains a robust, asynchronous **Automated Machine Learning (AutoML) Platform** designed for processing tabular data. It effortlessly handles everything from data profiling and feature engineering to hyperparameter tuning, model explainability, and deployment packaging. 

Simply upload a CSV dataset, specify your target column, and the platform will handle the rest—ultimately delivering a containerized, production-ready inference API alongside comprehensive insights.

## ✨ Key Features
- **Automated Machine Learning**: Powered by **FLAML** for fast, efficient hyperparameter tuning and model selection across advanced tree-based models (LightGBM, Random Forest, Extra Trees).
- **Asynchronous Architecture**: Built on **FastAPI**, **Celery**, and **Redis** to ensure highly scalable, non-blocking background job processing.
- **Experiment Tracking**: Integrated **MLflow** server automatically tracks metrics, captures hyperparameters, and stores model artifacts.
- **Explainable AI (XAI)**: Generates detailed **SHAP** summary plots and feature importance charts for model transparency and trustworthiness.
- **Data Profiling**: Auto-generates detailed HTML reports analyzing missing values and statistical summaries before model training begins.
- **Zero-Touch Deployment**: Automatically packages the best performing model into a production-ready FastAPI inference service, complete with a `Dockerfile` and `requirements.txt`.

---

## 🏗️ Architecture Stack
* **API Gateway**: FastAPI
* **Task Queue**: Celery & Redis Message Broker
* **AutoML Engine**: FLAML, Scikit-Learn, Pandas
* **Model Explainability**: SHAP, Matplotlib
* **Experiment Tracking**: MLflow (SQLite backend)
* **Containerization**: Docker & Docker Compose

---

## 🚀 Quick Start

### Prerequisites
* [Docker](https://docs.docker.com/get-docker/) and [Docker Compose](https://docs.docker.com/compose/install/)

### 1. Setup Environment
Clone the repository and set up your environment variables:
```bash
cp .env.example .env
```

### 2. Launch the Platform
Spin up the entire infrastructure using Docker Compose:
```bash
docker-compose up --build -d
```
*(This will launch the FastAPI backend, Celery Worker, Redis broker, and MLflow tracking server.)*

### 3. Access Dashboards
* **API Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
* **MLflow Tracking Dashboard**: [http://localhost:5000](http://localhost:5000)

---

## 💻 API Usage Guide

### 1. Submit an AutoML Job
Send a POST request to `/jobs` with your dataset and configuration.
```bash
curl -X POST http://localhost:8000/jobs \
  -F "file=@dataset.csv" \
  -F "target_column=target" \
  -F "task_type=classification" \
  -F "time_budget_seconds=60"
```
*Returns a `job_id` indicating the task has been queued.*

### 2. Check Job Status
Track the progress of your AutoML pipeline in real-time.
```bash
curl http://localhost:8000/jobs/{job_id}
```

### 3. Retrieve Job Results
Once the status is `SUCCESS`, fetch the final evaluation metrics and details of the best model.
```bash
curl http://localhost:8000/jobs/{job_id}/results
```

---

## 📁 Output Artifacts
For every successful job, the system generates a comprehensive suite of artifacts in the local `./output/<job_id>/` directory:

| Artifact | Description |
|----------|-------------|
| 📊 `summary_report.html` | Master report linking all insights and showing the best model details. |
| 🔍 `data_profile.html` | Pre-training data health analysis (missing values, statistics). |
| 🏆 `leaderboard.csv` | Performance metrics across all models trained during the time budget. |
| 🧠 `best_model.pkl` | Serialized Scikit-Learn Pipeline (Preprocessor + Estimator). |
| 📈 `feature_importance.png` | Visual ranking of the most impactful features. |
| 📉 `shap_summary.png` | Detailed SHAP summary plot for model explainability. |
| 🚢 **`deployment/`** | A directory containing a ready-to-build inference server. |

---

## 🚢 Serving the Best Model
Deploying the winning model is completely automated. Once your job completes, navigate to the generated deployment package to launch your inference server:

```bash
cd output/<job_id>/deployment

# Build the inference container
docker build -t automl-inference-api .

# Run the inference container
docker run -d -p 8080:8080 automl-inference-api
```

Your production inference endpoint will immediately be live and accepting predictions at `http://localhost:8080/predict`.

---
<div align="center">
  <i>Engineered for scale, speed, and transparency.</i>
</div>
