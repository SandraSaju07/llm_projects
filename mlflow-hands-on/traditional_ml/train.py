
import pandas as pd
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

# 1. Load dataset
df = pd.read_csv("data/customer_churn.csv")

# 2. Separate features and target
X = df.drop(columns=["churn"])
y = df["churn"]

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# 4. Define experiment configurations
configurations = [
    {"n_estimators": 50, "max_depth": 3},
    {"n_estimators": 100, "max_depth": 5},
    {"n_estimators": 200, "max_depth": 10},
]

# 5. Select MLflow tracking uri &  experiment
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("customer-churn-prediction")

# 6. Train and track each configuration
for config in configurations:

    with mlflow.start_run(
        run_name=f"rf_{config['n_estimators']}_{config['max_depth']}"
    ):

        # Initialise model
        model = RandomForestClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            random_state=42,
        )

        # Train model
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)

        # Create confusion matrix
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred)

        plt.title("Customer Churn Confusion Matrix")
        plt.savefig("confusion_matrix.png")
        plt.close()

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        # Log parameters
        mlflow.log_params(config)

        # Log metrics
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        })

        # Confusion matrix as an MLflow artifact
        mlflow.log_artifact("confusion_matrix.png")

        # Log the trained model
        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            input_example=X_train.head(5),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print(f"\nRun: {mlflow.active_run().info.run_id}")
        print(f"Configuration: {config}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-score: {f1:.4f}")