
import tiktoken

encoding = tiktoken.get_encoding("o200k_harmony") # the tokenizer gpt-oss uses

ids = encoding.encode("i love myself!")
print(ids)
texts = [encoding.decode([id]) for id in ids]
print(texts)
print(encoding.decode(ids))

for text in ["refund", "unsubscribing", "My parcel has not arrived", "मेरा पार्सल नहीं आया"]:
    ids = encoding.encode(text)
    print(f"{len(ids)} {[encoding.decode([id]) for id in ids]}")

ids = encoding.encode("The parcel arrived but the box was crushed")
print(ids)

print(encoding.decode(ids))

print(encoding.n_vocab , "tokens")

ids = encoding.encode("sandra saju")
print(ids)
print([encoding.decode([id]) for id in ids])

ids = encoding.encode("sandrasaju654@gmail.com")
print(ids)
print([encoding.decode([id]) for id in ids])

ids = encoding.encode("refund")
print(ids)
print([encoding.decode([id]) for id in ids])

ids = encoding.encode(" refund")
print(ids)
print([encoding.decode([id]) for id in ids])

ids = encoding.encode("1234567")
print(ids)
print([encoding.decode([id]) for id in ids])