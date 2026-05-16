import os
import shutil
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import shap
import mlflow
import json
from flaml import AutoML
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def generate_profile_report(df, output_path):
    html = "<html><head><title>Data Profile</title></head><body>"
    html += "<h1>Data Profile</h1>"
    
    html += "<h2>Missing Values</h2>"
    missing = df.isnull().sum().to_frame("Missing Values")
    html += missing.to_html()
    
    html += "<h2>Statistical Summary</h2>"
    html += df.describe(include='all').to_html()
    
    html += "</body></html>"
    
    with open(output_path, "w") as f:
        f.write(html)

def run_automl(job_id, file_path, target_column, task_type, time_budget_seconds):
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    experiment_name = f"automl-job-{job_id}"
    mlflow.set_experiment(experiment_name)
    
    df = pd.read_csv(file_path)
    output_dir = os.path.join("/app/output", job_id)
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Profile Report
    generate_profile_report(df, os.path.join(output_dir, "data_profile.html"))
    
    # 2. Preprocessing
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    transformers = []
    if numeric_features:
        transformers.append(('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numeric_features))
    if categorical_features:
        transformers.append(('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_features))
        
    preprocessor = ColumnTransformer(transformers=transformers)
    
    X_preprocessed = preprocessor.fit_transform(X)
    
    # AutoML
    automl = AutoML()
    metric = 'accuracy' if task_type == 'classification' else 'r2'
    log_file = os.path.join(output_dir, 'flaml.log')
    automl_settings = {
        "time_budget": time_budget_seconds,
        "metric": metric,
        "task": task_type,
        "log_file_name": log_file,
        "ensemble": True,
        "estimator_list": ['lgbm', 'rf', 'extra_tree']
    }
    
    with mlflow.start_run(run_name=f"run_{job_id}") as run:
        automl.fit(X_train=X_preprocessed, y_train=y, **automl_settings)
        
        mlflow.set_tag("job_id", job_id)
        mlflow.log_params(automl.best_config)
        mlflow.log_metric("best_cv_score", 1 - automl.best_loss)
        
        best_pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('automl', automl)
        ])
        
        model_path = os.path.join(output_dir, "best_model.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(best_pipeline, f)
            
        mlflow.log_artifact(model_path)
        
        # Leaderboard
        leaderboard_data = []
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        if 'learner' in data and 'validation_loss' in data:
                            leaderboard_data.append({
                                'model_id': data.get('record_id', len(leaderboard_data)),
                                'model_type': data['learner'],
                                'mean_cv_score': 1 - data['validation_loss'],
                                'metric': metric
                            })
                    except:
                        pass
        if leaderboard_data:
            lb_df = pd.DataFrame(leaderboard_data)
            lb_df = lb_df.loc[lb_df.groupby('model_type')['mean_cv_score'].idxmax()]
        else:
            lb_df = pd.DataFrame([{'model_id': 0, 'model_type': automl.best_estimator, 'mean_cv_score': 1 - automl.best_loss, 'metric': metric}])
            
        lb_df.to_csv(os.path.join(output_dir, "leaderboard.csv"), index=False)
        
        # SHAP
        X_sample = X.sample(min(100, len(X)))
        try:
            # Model agnostic explainer on pipeline
            explainer = shap.Explainer(best_pipeline.predict, X_sample)
            shap_values = explainer(X_sample)
            
            # SHAP Summary Plot
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_sample, show=False)
            plt.savefig(os.path.join(output_dir, "shap_summary.png"), bbox_inches='tight')
            plt.close()
            
            # Feature Importance Bar Plot
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
            plt.savefig(os.path.join(output_dir, "feature_importance.png"), bbox_inches='tight')
            plt.close()
        except Exception as e:
            print("SHAP failed:", e)
            # Create dummy plots if SHAP fails
            plt.figure(figsize=(10, 6))
            plt.text(0.5, 0.5, 'SHAP Explainer Failed', ha='center', va='center')
            plt.savefig(os.path.join(output_dir, "shap_summary.png"))
            plt.savefig(os.path.join(output_dir, "feature_importance.png"))
            plt.close()

        # Summary Report
        html_content = f"""
        <html>
        <head><title>AutoML Report</title></head>
        <body>
        <h1>Data Summary</h1>
        <a href="data_profile.html">View Data Profile</a>
        <h1>Best Model</h1>
        <p>Algorithm: {automl.best_estimator}</p>
        <p>Score: {1 - automl.best_loss} ({metric})</p>
        <h1>Leaderboard</h1>
        {lb_df.to_html(index=False)}
        <h1>Feature Importance</h1>
        <img src="feature_importance.png" width="600">
        <h1>Explainability</h1>
        <img src="shap_summary.png" width="600">
        </body>
        </html>
        """
        with open(os.path.join(output_dir, "summary_report.html"), "w") as f:
            f.write(html_content)
            
        # Deployment Package
        deploy_dir = os.path.join(output_dir, "deployment")
        os.makedirs(deploy_dir, exist_ok=True)
        shutil.copy(model_path, os.path.join(deploy_dir, "model.pkl"))
        
        main_py_content = """from fastapi import FastAPI
import pickle
import pandas as pd
from pydantic import BaseModel
from typing import List, Dict, Any

app = FastAPI()

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

class PredictRequest(BaseModel):
    data: List[Dict[str, Any]]

@app.post("/predict")
def predict(req: PredictRequest):
    df = pd.DataFrame(req.data)
    predictions = model.predict(df)
    return {"predictions": predictions.tolist()}
"""
        with open(os.path.join(deploy_dir, "main.py"), "w") as f:
            f.write(main_py_content)
            
        req_txt = "fastapi\\nuvicorn\\npandas\\nscikit-learn\\nflaml\\npydantic\\n"
        with open(os.path.join(deploy_dir, "requirements.txt"), "w") as f:
            f.write(req_txt)
            
        docker_content = """FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
"""
        with open(os.path.join(deploy_dir, "Dockerfile"), "w") as f:
            f.write(docker_content)
            
        return {
            "best_model_name": automl.best_estimator,
            "best_model_score": 1 - automl.best_loss,
            "evaluation_metric": metric,
            "mlflow_run_id": run.info.run_id
        }
