import mlflow # type: ignore
from mlflow import MlflowClient # type: ignore

# Connect to the tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Best run ID from the MLflow UI
run_id = "e6ff6da8b863459982181e91c59f59d5"

# Model registry name
model_name = "customer-churn-model"

# Location of the logged model
model_uri = f"runs:/{run_id}/random_forest_model"

# Register the logged model
model_version = mlflow.register_model(
    model_uri=model_uri,
    name=model_name,
)

print(f"Registered model: {model_version.name}")
print(f"Model version: {model_version.version}")

# Assign an alias
client = MlflowClient()

client.set_registered_model_alias(
    name=model_name,
    alias="champion",
    version=model_version.version,
)

print("Alias 'champion' assigned successfully!")