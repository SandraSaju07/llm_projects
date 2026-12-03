from groq import Groq

client = Groq()

structured = """
You sort customer support tickets for an online shop.

Categories:
- billing: payments, charges, refunds, delivery fee
- shipping: parcels, delivery, damaged boxes
- other: account changes, cancelling an order, anything else

Priority: 1 (most urgent) to 5 (can wait)

Reply with one line of JSON and nothing else, like this:
{"category": "shipping", "priority": 5}
"""

examples = [
    {"role": "user", "content": "I paid delivery fee twice for the courier"},
    {"role": "assistant", "content": '{"category": "billing", "priority": 3}'},
    {"role": "user", "content": "You took money from my card two times"},
    {"role": "assistant", "content": '{"category": "billing", "priority": 4}'},
    {"role": "user", "content": "Where is my delivery? It is a week late"},
    {"role": "assistant", "content": '{"category": "shipping", "priority": 3}'},
    {"role": "user", "content": "Can I change the email on my account?"},
    {"role": "assistant", "content": '{"category": "other", "priority": 2}'}
]

vague = "Sort this support ticket into billing, shipping or other and give it a priority."

for model in client.models.list().data:
    if model.id in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
        per_million_in = float(model.pricing["prompt"]) * 1_000_000
        per_million_out = float(model.pricing["completion"]) * 1_000_000
        print(f"{model.id}-> input token price: {per_million_in}, output token price: {per_million_out}")

prices = next(model.pricing for model in client.models.list().data if model.id == "openai/gpt-oss-120b")

messages = [
    {"role": "system", "content": structured},
    *examples,
    {"role":"user", "content":"My paercel has not arived"}
]
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=messages,
    reasoning_effort="low"
)
usage = response.usage

cost = usage.prompt_tokens * float(prices["prompt"]) + usage.completion_tokens * float(prices["completion"])
print(usage.prompt_tokens, "tokens in", usage.completion_tokens, "tokens out")
print(f"${cost:.6f} for this ticket")
print(f"${cost * 50_000:.2f} for 50,000 tickets")

import tiktoken

texts = ["My parcel has not arrived", "मेरा पार्सल नहीं आया", "1234567"]
for name in ["o200k_harmony", "o200k_base", "cl100k_base"]:
    encoding = tiktoken.get_encoding(name)
    print(f"{name}: {[len(encoding.encode(text)) for text in texts]}")

messages = [
    {"role": "system", "content": vague},
    *examples,
    {"role":"user", "content":"My paercel has not arived"}
]
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=messages
)
usage = response.usage

cost = usage.prompt_tokens * float(prices["prompt"]) + usage.completion_tokens * float(prices["completion"])
print(usage.prompt_tokens, "tokens in", usage.completion_tokens, "tokens out")
print(f"${cost:.6f} for this ticket")
print(f"${cost * 50_000:.2f} for 50,000 tickets")