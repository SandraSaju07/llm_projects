import math

def softmax(scores):
    exps = {word: math.exp(score) for word, score in scores.items()}
    total = sum(exps.values())
    return {word: exp / total for word, exp in exps.items()}

# made-up scores for the word after "The cat sat on the"
scores = {"mat": 4.0, "floor": 3.1, "sofa": 2.6, "roof": 1.2, "moon": -1.5}

probs = softmax(scores)
ranked = sorted(probs, key=probs.get, reverse=True)  # likeliest first

# with top_p = 0.9 and top_k = 2
kept_ones, total_prob = [], 0.0
for word in probs:
    if total_prob >= 0.9:
        break
    kept_ones.append(word)
    total_prob += probs[word]

print(f"top_p = 0.9 keeps {kept_ones} with total {round(total_prob, 3)} probability")
print(f"top_k = 2 keeps {ranked[:2]}")

from groq import Groq

client = Groq()

# with temperature 2 which is maxium
for top_p in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    names = []
    for _ in range(3):
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "user",
                    "content": "Suggest me a unique, cool, amazing and not already existing name for a YouTube channel featuring technical content like AI / ML /DL etc. Keep it a coined term like Veritasium. Reply with the name only."
                }
            ],
            temperature=2,
            top_p=top_p,
        )
        names.append(response.choices[0].message.content)
    print(f"{top_p}: {names}")

# Groq doesnt have top k sampling parameter
"""client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages="What is 1 + 1?",
    top_k=0.3,
)"""

for model in client.models.list().data:
    if model.id == "openai/gpt-oss-120b":
        print(model.supported_sampling_parameters)