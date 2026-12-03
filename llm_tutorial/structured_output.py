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

print(check('{"category": "billing", "priority": 4}'))
print(check("**Category:** Billing"))
print(check('{"category": "refunds", "priority": 3}'))
print(check('{"category": ""billing", "priroity": 9}'))
print(check('{"category": ""billing", "priroity": "4"}'))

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

tickets = [
    ("I was charged twice for one order", "billing"),
    ("My parcel has not arrived", "shipping"),
    ("Can I get a refund for the blue mug?", "billing"),
    ("How do I change my password?", "other"),
    ("The parcel arrived but the box was crushed", "shipping"),
    ("The courier asked me to pay a delivery fee at the door", "billing"),
    ("I want to cancel my order before it ships", "other"),
]

prompts = {
    "vague": [{"role": "system", "content": vague}],
    "structured": [{"role": "system", "content": structured}],
    "few-shot-structured": [{"role": "system", "content": structured},
                           *examples]
}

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

for label, prompt in prompts.items():
    answers = [check(ask(prompt + [{"role": "user", "content": text}])) for text, _ in tickets]
    passed = sum(answer is not None for answer in answers)
    failed = [text for text, _ in tickets if check(ask(prompt + [{"role": "user", "content": text}])) is None]
    print(f"Passed {passed} out of {len(answers)} for {label} type prompt.")
    print(f"Failed answers are: {failed} for {label} type prompt.")