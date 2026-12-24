import mlflow
import mlflow.sklearn
import pandas as pd

# Connect to MLflow tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Load the model using its registered name and alias
model_uri = "models:/customer-churn-model@champion"

model = mlflow.sklearn.load_model(model_uri)

# New customer data
new_customers = pd.DataFrame({
    "tenure_months": [12, 60],
    "monthly_charges": [100.0, 40.0],
    "support_calls": [8, 1],
    "contract_months": [1, 24],
})

# Make predictions
predictions = model.predict(new_customers)

new_customers["predicted_churn"] = predictions

print(new_customers)