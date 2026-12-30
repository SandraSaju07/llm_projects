import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

template = """
You are a helpful customer support assistant.

Answer the user's question using only the provided context.
If the context does not contain the answer, clearly say that
you don't have enough information.

Context:
{{context}}

Question:
{{question}}

Answer:
"""

prompt = mlflow.genai.register_prompt(
    name="customer-support-rag-prompt",
    template=template,
    commit_message="Initial RAG prompt",
)

print(f"Registered prompt: {prompt.name}")
print(f"Version: {prompt.version}")