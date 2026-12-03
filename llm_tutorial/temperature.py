import math

def softmax(scores):
    exps = {word: math.exp(score) for word, score in scores.items()}
    total = sum(exps.values())
    return {word: exp / total for word, exp in exps.items()}

# made-up scores for the word after "The cat sat on the"
scores = {"mat": 4.0, "floor": 3.1, "sofa": 2.6, "roof": 1.2, "moon": -1.5}

for temperature in [0.1, 0.2, 0.5, 1.0, 1.8, 2.0, 3.0]:
    probs = softmax({word: score / temperature for word, score in scores.items()})
    print(temperature, {word: round(prob,2) for word, prob in probs.items()})

from groq import Groq

client = Groq()

prompt = [
    {"role": "user", "content": "Suggest a name for a YouTub channel, keep it unique, simple, creative and short. Reply with the suggested name only."}
]

for temperature in [i / 10 for i in range(1, 11)]:
    names = []
    for _ in range(3):
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=prompt,
            temperature=temperature,
        )
        names.append(response.choices[0].message.content)
    print(f"{temperature}: {names}")

