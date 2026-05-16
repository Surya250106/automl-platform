from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
import uuid
import os
import shutil
from datetime import datetime
from celery.result import AsyncResult
from celery_app import celery_app

app = FastAPI()

OUTPUT_DIR = "/app/output"

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/jobs", status_code=202)
async def submit_job(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    task_type: str = Form(...),
    time_budget_seconds: int = Form(...)
):
    job_id = str(uuid.uuid4())
    job_dir = os.path.join(OUTPUT_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    
    file_path = os.path.join(job_dir, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    task = celery_app.send_task(
        "tasks.run_automl_job",
        args=[job_id, file_path, target_column, task_type, time_budget_seconds],
        task_id=job_id
    )
    
    return {"job_id": job_id, "status": "PENDING"}

@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    task = AsyncResult(job_id, app=celery_app)
    
    status = task.status
    start_time = None
    end_time = None
    
    if task.info and isinstance(task.info, dict):
        start_time = task.info.get("start_time")
        end_time = task.info.get("end_time")
        if task.status == "PROGRESS":
            status = "RUNNING"
            
    if status == "STARTED":
        status = "RUNNING"
        
    if status == "SUCCESS" and task.info and isinstance(task.info, dict):
        start_time = task.info.get("start_time")
        end_time = task.info.get("end_time")
        
    return {
        "job_id": job_id,
        "status": status,
        "start_time": start_time,
        "end_time": end_time
    }

@app.get("/jobs/{job_id}/results")
async def get_job_results(job_id: str):
    task = AsyncResult(job_id, app=celery_app)
    if task.status != "SUCCESS":
        raise HTTPException(status_code=404, detail="Job not complete or invalid ID")
        
    result = task.result
    if not result:
        raise HTTPException(status_code=404, detail="Result not found")
        
    return {
        "job_id": job_id,
        "best_model_name": result.get("best_model_name"),
        "best_model_score": result.get("best_model_score"),
        "evaluation_metric": result.get("evaluation_metric"),
        "mlflow_run_id": result.get("mlflow_run_id")
    }
