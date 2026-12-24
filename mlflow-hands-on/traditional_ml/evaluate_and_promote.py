import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow import MlflowClient
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# Connect to MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

MODEL_NAME = "customer-churn-model"
CHAMPION_ALIAS = "champion"

# Candidate run ID copied from MLflow UI
candidate_run_id = "21b51953f9204781995762efb60807f0"

# Load the same dataset and test split used during training
df = pd.read_csv("data/customer_churn.csv")

X = df.drop(columns=["churn"])
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Load current champion
champion_uri = f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}"
champion_model = mlflow.sklearn.load_model(champion_uri)

# Load candidate model
candidate_uri = f"runs:/{candidate_run_id}/random_forest_model"
candidate_model = mlflow.sklearn.load_model(candidate_uri)

# Evaluate both models on the same test data
champion_predictions = champion_model.predict(X_test)
candidate_predictions = candidate_model.predict(X_test)

champion_f1 = f1_score(y_test, champion_predictions)
candidate_f1 = f1_score(y_test, candidate_predictions)

print(f"Champion F1:  {champion_f1:.4f}")
print(f"Candidate F1: {candidate_f1:.4f}")

# Promotion decision
if candidate_f1 > champion_f1:

    print("\nCandidate performs better. Registering it...")

    # Register candidate as a new version
    new_version = mlflow.register_model(
        model_uri=candidate_uri,
        name=MODEL_NAME,
    )

    # Move champion alias to the new version
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=CHAMPION_ALIAS,
        version=new_version.version,
    )

    print(f"Promoted version: {new_version.version}")

else:
    print("\nCandidate did not outperform champion.")
    print("Keeping the existing champion.")