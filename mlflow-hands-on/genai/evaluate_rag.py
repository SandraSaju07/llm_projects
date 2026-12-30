import mlflow
from dotenv import load_dotenv

from basic_app import rag_app

from mlflow.genai.scorers import (
    RetrievalRelevance,
    RetrievalSufficiency,
    RetrievalGroundedness,
)

load_dotenv()

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("customer-support-genai")

# Evaluation dataset
eval_dataset = [
    {
        "inputs": {
            "query": "What is the refund period?"
        },
        "expectations": {
            "expected_facts": [
                "Customers can request a refund within 30 days of purchase."
            ]
        },
    },
    {
        "inputs": {
            "query": "How long does a refund take?"
        },
        "expectations": {
            "expected_facts": [
                "Refunds are processed within 5 to 7 business days after approval."
            ]
        },
    },
    {
        "inputs": {
            "query": "What are the conditions for returning a product?"
        },
        "expectations": {
            "expected_facts": [
                "Products must be unused.",
                "Products must be returned in their original packaging."
            ]
        },
    },
]

JUDGE_MODEL = "groq:/qwen/qwen3.8-27b"

# Run evaluation
results = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=rag_app,
    scorers=[
        RetrievalRelevance(
            model=JUDGE_MODEL
        ),
        RetrievalSufficiency(
            model=JUDGE_MODEL
        ),
        RetrievalGroundedness(
            model=JUDGE_MODEL
        )
    ],
)

print(results)

#print("\nResult Columns:")
#print(results.result_df.columns.tolist())

#print("\nDetailed evaluation results:")
#print(results.result_df.to_string(index=False))