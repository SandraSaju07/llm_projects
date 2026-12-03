from groq import Groq

client = Groq()
prompt = [{"role":"user","content":"Write one-sentence apology to a customer whose paarcel is late."}]

for limit in (30, 300):
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=prompt,
        max_completion_tokens=limit,
    )

    choice = response.choices[0]
    print(limit, choice.finish_reason, choice.message.content)

response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=prompt,
        max_completion_tokens=300,
)
message = response.choices[0].message

print("Reasoning", message.reasoning)
print("Message", message.content)

print(response.usage.completion_tokens, "completion tokens in total",
          response.usage.completion_tokens_details.reasoning_tokens, "reasoning tokens")

prompt = [{"role":"user","content":"Write 3-sentence apology to a customer whose parcel is late."}]
for limit in (30, 60, 100, 300):
    response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=prompt,
            max_completion_tokens=limit,
            reasoning_effort="low",
        )
    choice = response.choices[0]
    print(choice.finish_reason, response.usage.completion_tokens, 
          response.usage.completion_tokens_details.reasoning_tokens, repr(choice.message.content))
    
