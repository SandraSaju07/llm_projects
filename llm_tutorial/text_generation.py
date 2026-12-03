next_word = {
    "Your": {"refund": 0.6, "parcel": 0.4},
    "refund": {"is": 0.7, "was": 0.3},
    "is": {"on": 0.6, "late": 0.4},
    "on": {"its": 0.8, "the": 0.2},
    "its": {"way": 0.1, "own": 0.9}
}

words = ["Your"]
while words[-1] in next_word:
    options = next_word[words[-1]]
    words.append(max(options, key=options.get))  # Greedy Decoding
    print(" ".join(words))

from groq import Groq

client = Groq()

stream = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "user", "content": "Write a 3-sentence apology to a customer whose parcel is late."}
    ],
    stream=True,
)

for chunk in stream:
    piece = chunk.choices[0].delta.content
    if piece:
        print(piece, end="|")

print()

for prompt in [
    "Brightcard refunds within 14 days. What is the refund policy of Brightcart, the online shop? Answer in two sentences.",
    "Brightcard refunds within 14 days. Write a refund section of Brightcart's help page in two sentences."
]:
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role":"user", "content":prompt}
        ],
    )
    print(prompt)
    print(f" -> {response.choices[0].message.content}")

