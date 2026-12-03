from groq import Groq

client = Groq()

system = {
        "role": "system",
        "content": "You are FinCoach, a personal finance assistant. Reply in one short sentence."
    }

first = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        system,
        {"role": "user", "content": "My monthly take-home salary is 1,20,000"}
    ],
)
print(first.choices[0].message.content)

second = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        system,
        {"role": "user", "content": "What is monthly take home salary?"}
    ],
)
print(second.choices[0].message.content)

history = [
    system,
    {"role": "user", "content": "My take-home salary is 1,20,0000"},
    {"role": "assistant", "content": first.choices[0].message.content},
    {"role": "user", "content": "What is my take home salary?"},
]

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=history,
)
print(response.choices[0].message.content)

import tiktoken

encoding = tiktoken.get_encoding("o200k_harmony")
text = "Wrie a one-sentence apology to a customer whose parcel got delayed"
print(encoding.encode(text))
print(len(encoding.encode(text)), "tokens are there in the text")

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": text}],
)
print(response.usage.prompt_tokens, "tokens are there in the text")

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "system", "content": "You are a ticket handler assistant."},
              {"role": "user", "content": text}],
)
print(response.usage.prompt_tokens, "tokens are there in the text")