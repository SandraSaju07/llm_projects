from groq import Groq

client = Groq()

prompt = [
    {"role": "user",
    "content": "Write a six-word slogan for a small online tea shop."}
]

for run in range(3):
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=prompt,
        temperature=1,
    )
    print(run, response.choices[0].message.content)

for run in range(3):
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=prompt,
        temperature=1,
        seed=42,
    )
    print(run, response.choices[0].message.content)

for run in range(3):
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=prompt,
        temperature=1,
        seed=7,
    )
    print(run, response.choices[0].message.content)

for run in range(3):
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=prompt,
        temperature=0
    )   
    print(run, response.choices[0].message.content)