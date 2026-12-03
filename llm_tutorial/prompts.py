from groq import Groq

client = Groq()
MODEL = "openai/gpt-oss-120b"

def ask(messages, **settings):
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        **settings
    )
    return response.choices[0].message.content

print(ask(
    [{"role": "user", "content": "In one-sentence, what does a customer support ticket do?"}],
    temperature=0
    ))

tickets = [
    ("I was charged twice for one order", "billing"),
    ("My parcel has not arrived", "shipping"),
    ("Can I get a refund for the blue mug?", "billing"),
    ("How do I change my password?", "other"),
    ("The parcel arrived but the box was crushed", "shipping"),
    ("The courier asked me to pay a delivery fee at the door", "billing"),
    ("I want to cancel my order before it ships", "other"),
]

vague = "Sort this support ticket into billing, shipping or other and give it a priority."

for text, expected in tickets:
    answer = ask([{"role": "system", "content": vague},
                  {"role": "user", "content": text}
                  ])
    print(f"{expected:9} {answer!r}")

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

for text, expected in tickets:
    answer = ask([
        {"role": "system", "content": structured},
        {"role": "user", "content": text}
    ])
    print(f"{expected} {answer!r}")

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

for text, expected in tickets:
    messages = [
        {"role": "system", "content": structured},
        *examples,
        {"role": "user", "content": text}]
    print(f"{expected:9}: {ask(messages)!r}")