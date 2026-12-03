from importlib.metadata import version
from groq import Groq

print("Version of Groq: ", version("groq"))

client = Groq()
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "user", "content": "Reply with the single word: eureka"}
    ],
)

print(response.choices[0].message.content)
print(response.model)

for model in client.models.list().data:
    print(model.id)

models = {model.id: model for model in client.models.list().data}
#print(models)

for name in ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]:
    model = models[name]
    print(f"{name} | made by: {model.owned_by} | weights: {model.hugging_face_id} | context window: {model.context_window}")


question = [{"role": "user", "content": "In one sentence, what is refund?"}]

for name in ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]:
    response = client.chat.completions.create(model=name, messages=question)
    print(name)
    print(" ", response.choices[0].message.content)

question = [{"role": "user", "content": "how to obtain a pair extraordinate badge in github?"}]

"""for name in ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]:
    response = client.chat.completions.create(model=name, messages=question)
    print(name)
    print(" ", response.choices[0].message.content)
"""
print(sorted(model.id for model in client.models.list().data))