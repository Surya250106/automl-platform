import os
import time
from datetime import datetime
from celery import Celery
from automl import run_automl

celery_app = Celery(
    "automl_worker",
    broker=os.environ.get("CELERY_BROKER_URL", "redis://redis:6379/0"),
    backend=os.environ.get("CELERY_BROKER_URL", "redis://redis:6379/0")
)

@celery_app.task(name="tasks.run_automl_job", bind=True)
def run_automl_job(self, job_id, file_path, target_column, task_type, time_budget_seconds):
    start_time = datetime.utcnow().isoformat()
    self.update_state(state='PROGRESS', meta={'start_time': start_time, 'end_time': None})
    try:
        result = run_automl(job_id, file_path, target_column, task_type, time_budget_seconds)
        end_time = datetime.utcnow().isoformat()
        return {**result, "start_time": start_time, "end_time": end_time}
    except Exception as e:
        end_time = datetime.utcnow().isoformat()
        self.update_state(state='FAILURE', meta={'start_time': start_time, 'end_time': end_time, 'exc_type': type(e).__name__, 'exc_message': str(e)})
        raise e
