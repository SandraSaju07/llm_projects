import time

from groq import Groq

from prompt import BEFORE, AFTER, EXAMPLES, TICKETS, check

MODEL = "openai/gpt-oss-20b"
client = Groq()
prices = next(model.pricing for model in client.models.list().data if model.id == MODEL)

def sort_tickets(system, text):
    messages = [
        {"role":"system", "content":system},
        #*EXAMPLES,
        {"role":"user", "content":text}
    ]
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0
    )
    return response.choices[0].message.content, response.usage

def run(label, system):

    right, tokens_in, tokens_out = 0, 0, 0
    started = time.perf_counter()
    print(label)

    for text, expected in TICKETS:
        answer, usage = sort_tickets(system, text)
        tokens_in, tokens_out = tokens_in + usage.prompt_tokens, tokens_out + usage.completion_tokens
        result = check(answer)
        ok = result is not None and result.category == expected
        right += ok
        print(f"  {'ok ' if ok else 'BAD'} {expected:9} {answer}")

    seconds = time.perf_counter() - started
    cost = tokens_in * float(prices["prompt"]) + tokens_out * float(prices["completion"])
    print(f"  accuracy {right} / {len(TICKETS)}, {tokens_in} tokens in, {tokens_out} tokens out, "
          f"${cost:.6f} cost, {seconds / len(TICKETS):.2f} seconds per ticket")

run("BEFORE", BEFORE)
run("AFTER", AFTER)