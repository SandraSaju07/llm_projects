import mlflow

from mlflow.genai.scorers import (
    RetrievalRelevance,
    RetrievalSufficiency,
    RetrievalGroundedness,
)
from langchain_core.prompts import ChatPromptTemplate

from basic_app import rag_app

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("customer-support-genai")

eval_dataset = [
    {
        "inputs": {"query": "What is the refund period?"},
        "expectations": {
            "expected_facts": [
                "Customers can request a refund within 30 days of purchase."
            ]
        },
    },
    {
        "inputs": {"query": "How long does a refund take?"},
        "expectations": {
            "expected_facts": [
                "Refunds are processed within 5 to 7 business days after approval."
            ]
        },
    },
    {
        "inputs": {"query": "What are the conditions for returning a product?"},
        "expectations": {
            "expected_facts": [
                "Products must be unused.",
                "Products must be returned in their original packaging."
            ]
        },
    },
]

JUDGE_MODEL = "groq:/qwen/qwen3.8-27b"

scorers = [
    RetrievalRelevance(model=JUDGE_MODEL),
    RetrievalSufficiency(model=JUDGE_MODEL),
    RetrievalGroundedness(model=JUDGE_MODEL),
]

for version in [1, 2]:
    print(f"\nEvaluating prompt version {version}...")

    registered_prompt = mlflow.genai.load_prompt(
        f"prompts:/customer-support-rag-prompt/{version}"
    )

    results = mlflow.genai.evaluate(
        data=eval_dataset,
        predict_fn=lambda query: rag_app(
            query,
            prompt_override=ChatPromptTemplate.from_template(
                registered_prompt.to_single_brace_format()
            ),
        ),
        scorers=scorers,
    )

    print(f"Completed evaluation for version {version}")
    print(results)