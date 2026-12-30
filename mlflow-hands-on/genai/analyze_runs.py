import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

run_ids = [
    "0489c78b2acf46669f6d1021c7dfbc01",
    "0d1e10a3931245b4a52c878ec41846f9",
]

for run_id in run_ids:
    run = mlflow.get_run(run_id)

    print(f"\nRun: {run.info.run_name}")
    print(f"Run ID: {run.info.run_id}")

    print("\nTags:")
    for key, value in run.data.tags.items():
        print(f"{key}: {value}")

    print("\nMetrics:")
    for key, value in run.data.metrics.items():
        print(f"{key}: {value}")
