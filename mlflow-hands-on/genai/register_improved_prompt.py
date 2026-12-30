import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

template = """
You are a reliable customer support assistant.

Answer the user's question using only the provided context.

Follow these rules:
1. Give a clear and concise answer.
2. Include only information explicitly supported by the context.
3. Never make assumptions or invent details.
4. If the context does not contain enough information,
   clearly state that you don't know.
5. If multiple conditions apply, mention all relevant conditions.

Context:
{{context}}

Question:
{{question}}

Answer:
"""

prompt = mlflow.genai.register_prompt(
    name="customer-support-rag-prompt",
    template=template,
    commit_message="Improve answer accuracy and reduce unsupported claims",
)

print(f"Registered prompt: {prompt.name}")
print(f"Version: {prompt.version}")