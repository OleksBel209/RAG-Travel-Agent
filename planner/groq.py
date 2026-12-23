"""The one place that talks to Groq: a structured reply, or plain text."""

import os

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

DEFAULT_MODEL = "openai/gpt-oss-120b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# The free tier allows 8,000 tokens a minute. When it runs out, Groq says how long to wait and the client retries.
RETRIES = 5


def structured(system_prompt: str, content: str, schema):
    """One structured-output call at temperature 0. Returns a schema object."""
    client, model = _client()
    completion = _send(
        client.chat.completions.parse, model=model, messages=_messages(system_prompt, content), response_format=schema
    )
    message = completion.choices[0].message
    if message.parsed is None:
        raise RuntimeError(message.refusal or f"model returned no {schema.__name__}")
    return message.parsed


def say(system_prompt: str, content: str) -> str:
    """One plain-text call at temperature 0."""
    client, model = _client()
    completion = _send(client.chat.completions.create, model=model, messages=_messages(system_prompt, content))
    message = completion.choices[0].message
    text = (message.content or "").strip()
    if not text:
        raise RuntimeError(getattr(message, "refusal", None) or "model returned no text")
    return text


def _send(call, **request):
    try:
        return call(temperature=0, **request)
    except RateLimitError as error:
        print(f"[groq] {error}", flush=True)
        raise RuntimeError("Groq's free limit is used up for now. Wait a few minutes and try again.") from error


def _messages(system_prompt: str, content: str) -> list[dict]:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]


def _client() -> tuple[OpenAI, str]:
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing")
    client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL, max_retries=RETRIES)
    return client, os.environ.get("GROQ_MODEL") or DEFAULT_MODEL
