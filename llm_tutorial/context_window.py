from groq import Groq

client = Groq()

for model in client.models.list().data:
    if model.id == "openai/gpt-oss-120b":
        print(f"Context Window: {model.context_window}")
        print(f"Longest Answer: {model.max_completion_tokens}")

system = {"role": "system", "content": "You are FinCoach, a personal finance assistant. Reply in one sentence."}

turns = [
    "My monthly take home salary is 1,20,000.",
    "My expense on this month is 60,000.",
    "What is the most important thing I should do this month?"
]

history = [system]
for turn in turns:
    history.append({"role": "user", "content": turn})
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=history,
    )
    history.append({"role": "assistant", "content": response.choices[0].message.content})
    print(len(history), "messages", response.usage.prompt_tokens, "tokens sent.")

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

conversation = [{"role": "system", "content": structured}]

for turn in range(40):
    conversation.append({"role": "user", "content": f"Ticket:{turn} My parcel has not arrived."})
    conversation.append({"role": "assistant", "content": '{"categories": "shipping", "priority": 3}'})

import tiktoken

encoding = tiktoken.get_encoding("o200k_harmony")

def count_tokens(messages):
    return sum(len(encoding.encode(message["content"])) for message in messages)

def trim(messages, budget):
    system, rest = messages[:1], messages[1:]
    while rest and count_tokens(system + rest) > budget:
        rest = rest[2:]
    return system + rest

print(len(conversation), "messages", count_tokens(conversation), "tokens")

short = trim(conversation, budget=500)
print(len(short), "messages", count_tokens(short), "tokens")

print("oldest kept:", short[1]["content"])

short = trim(conversation, budget=200)
print(len(short), "messages", count_tokens(short), "tokens")

print("oldest kept:", short[1]["content"])

def trim(messages, budget):
    system, rest = messages[:1], messages[1:]
    while rest and count_tokens(system + rest) > budget:
        rest = rest[1:]
    return system + rest

short = trim(conversation, budget=500)
print(len(short), "messages", count_tokens(short), "tokens")

print("oldest kept:", short[2]["content"])