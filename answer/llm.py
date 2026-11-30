"""Connection to the LLM. One small interface, so the provider can be swapped.

Settings in .env:
    LLM_PROVIDER=openai          (only one so far; 'anthropic' can be added)
    LLM_MODEL=<model id>         (see: python answer/list_models.py)
    OPENAI_API_KEY=sk-...
"""

import json
import os
import time
from dataclasses import dataclass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    seconds: float = 0.0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input_tokens + other.input_tokens,
                     self.output_tokens + other.output_tokens,
                     self.cached_tokens + other.cached_tokens,
                     self.seconds + other.seconds)


class OpenAIProvider:
    def __init__(self, model: str | None = None):
        from openai import OpenAI

        self.model = model or os.environ["LLM_MODEL"]
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def generate_json(self, instructions: str, user_input: str, schema: dict,
                      schema_name: str) -> tuple[dict, Usage]:
        """Ask the model and get back a dict that follows `schema` exactly."""
        start = time.time()
        resp = self.client.responses.create(
            model=self.model,
            instructions=instructions,
            input=user_input,
            text={"format": {"type": "json_schema", "name": schema_name,
                             "schema": schema, "strict": True}},
        )
        u = resp.usage
        usage = Usage(
            input_tokens=u.input_tokens if u else 0,
            output_tokens=u.output_tokens if u else 0,
            cached_tokens=(u.input_tokens_details.cached_tokens
                           if u and u.input_tokens_details else 0),
            seconds=time.time() - start,
        )
        return json.loads(resp.output_text), usage


def get_provider():
    name = os.getenv("LLM_PROVIDER", "openai")
    if name == "openai":
        return OpenAIProvider()
    raise ValueError(f"Unknown LLM_PROVIDER: {name}")
