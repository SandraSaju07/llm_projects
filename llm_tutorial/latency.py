import time

from groq import Groq

client = Groq()

for request in ["Reply with one word: yes", "Write about 150 words on how parcels are delivered."]:
    started = time.perf_counter()
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role":"user", "content":request}],
        reasoning_effort="low"
    )
    seconds = time.perf_counter() - started
    print(f"{response.usage.completion_tokens} tokens took {seconds:.2f} seconds")
    print(f"Total Response Time for '{request}': {response.usage.completion_time:.2f} seconds")

start = time.perf_counter()
first, first_token = None, ""
stream = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "Write about 150 words on how parcels are delivered."}],
    stream=True,
)

for chunk in stream:
    if first is None and chunk.choices and chunk.choices[0].delta.content:
        first = time.perf_counter() - start
        first_token = chunk.choices[0].delta.content

total = time.perf_counter() - start

if first is not None:
    print(f"Time To First Token (TTFT): {first:.2f} seconds")
    print(f"Total Response Time: {total:.2f} seconds")