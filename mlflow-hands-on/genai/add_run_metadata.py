import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

runs = {
    1: "0489c78b2acf46669f6d1021c7dfbc01",
    2: "0d1e10a3931245b4a52c878ec41846f9",
}

for version, run_id in runs.items():
    client.set_tag(run_id, "prompt_name", "customer-support-rag-prompt")
    client.set_tag(run_id, "prompt_version", str(version))
    client.set_tag(run_id, "judge_model", "groq:/qwen/qwen3.3-70b")
    client.set_tag(run_id, "dataset_version", "v1")
    client.set_tag(run_id, "evaluation_type", "offline")

print("Evaluation run metadata updated.")