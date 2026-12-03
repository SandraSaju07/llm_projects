from groq import Groq
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal

client = Groq()

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "user", "content": "Classify this message, 'My parcel is late'. Respond in JSON format."}
    ],
    response_format={"type": "json_object"}
)

print(response.choices[0].message.content)

class Triage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float = Field(ge=0,le=100)
    reason: str

schema = Triage.model_json_schema()
print(f"The schema is {schema}")

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "user", "content": "Classify this message, 'My parcel is late'."}
    ],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "triage",
            "schema": schema,
            "strict": True
        }
    }
)

print(response.choices[0].message.content)


