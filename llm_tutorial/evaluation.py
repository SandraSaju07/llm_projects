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

from typing import Literal

from pydantic import BaseModel, Field, ValidationError

class Triage(BaseModel):
    category: Literal["billing", "shipping", "other"]
    priority: int = Field(ge=1, le=5)

def check(answer):
    try:
        return Triage.model_validate_json(answer)
    except ValidationError:
        return None

tickets = [
    ("I was charged twice for one order", "billing", 3),
    ("My parcel has not arrived", "shipping", 3),
    ("Can I get a refund for the blue mug?", "billing", 2),
    ("How do I change my password?", "other", 2),
    ("The parcel arrived but the box was crushed", "shipping", 3),
    ("The courier asked me to pay a delivery fee at the door", "billing", 3),
    ("I want to cancel my order before it ships", "other", 3),
    ("How should I delete this profile?", "other", 2),
    ("The quality of the product was really bad", "other", 2),
    ("How can I change my delivery partner?", "shipping", 2)
]

vague = "Sort this support ticket into billing, shipping or other and give it a priority."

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

def score(start):
    right = 0
    for text, expected_cat, expected_pty in tickets:
        print(ask(start + [{"role": "user", "content": text}], temperature=0))
        answer = check(ask(start + [{"role": "user", "content": text}], temperature=0))
        if answer is not None and answer.category == expected_cat and abs(answer.priority - expected_pty) <= 1:
            right += 1
    return right / len(tickets)

candidates = {
    "vague": [{"role": "system", "content": vague}],
    "structured": [{"role": "system", "content": structured}],
    "few-shot": [{"role": "system", "content": structured}, *examples]
}

for label, start in candidates.items():
    print(f"{label:15}{score(start):.0%}")