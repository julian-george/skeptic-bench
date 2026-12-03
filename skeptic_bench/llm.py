import os

from beaker.tracing import current_trace
from openai import AsyncOpenAI

CONSULTANT_MODEL = os.environ.get("CONSULTANT_MODEL", "gpt-6.1-terra")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-6.1-terra")


async def complete(model: str, messages: list[dict], response_format: dict | None = None) -> str:
    extra_arguments = {"response_format": response_format} if response_format else {}
    # A client per call: a shared AsyncOpenAI breaks when callers run on different event loops.
    async with AsyncOpenAI() as client:
        with current_trace().model_call(
            operation="chat", provider="openai", model=model, input_messages=messages
        ) as call:
            response = await client.chat.completions.create(model=model, messages=messages, **extra_arguments)
            call.output(response)
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError(f"{model} returned an empty message")
    return content
