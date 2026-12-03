scores = {"mat": 4.0, "floor": 3.1, "sofa": 2.6, "roof": 1.2, "moon": -1.5}

import math

def softmax(scores):
    exps = {word: math.exp(score) for word, score in scores.items()}
    total = sum(exps.values())
    return {word: exp / total for word, exp in exps.items()}

probs = softmax(scores)
for word, prob in probs.items():
    print(f"{word:6} {prob:.3f}")

print(f"Total: {round(sum(probs.values()), 3)}")

best = max(probs, key=probs.get)
print("the most likeliest word is ", best)
