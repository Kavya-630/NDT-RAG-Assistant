import os

from openai import OpenAI

from . import config

_client = None


def chat(messages, max_tokens=None, temperature=None):
    global _client
    if _client is None:
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=os.environ.get("LLM_API_KEY", "none"))
    resp = _client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=messages,
        max_tokens=max_tokens or config.MAX_NEW_TOKENS,
        temperature=config.TEMPERATURE if temperature is None else temperature,
    )
    return resp.choices[0].message.content.strip()