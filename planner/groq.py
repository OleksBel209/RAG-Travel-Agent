"""The one place that talks to Groq, through LangChain: a structured reply, plain text, or the model itself."""

import os

from dotenv import load_dotenv
from groq import BadRequestError, GroqError, RateLimitError
from langchain_groq import ChatGroq

DEFAULT_MODEL = "openai/gpt-oss-120b"
# The free tier allows 8,000 tokens a minute. When it runs out, Groq says how long to wait and the client retries.
RETRIES = 5
# Groq stops a reply at 2,048 tokens, and the model's hidden reasoning can use them all up, so nothing comes back. The
# second try gets this much. The first does not: Groq counts all of it against the limit, and refuses long requests.
MORE_ROOM = 4096


def model(**options) -> ChatGroq:
    load_dotenv()
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing")
    return ChatGroq(model=os.environ.get("GROQ_MODEL") or DEFAULT_MODEL, temperature=0, max_retries=RETRIES, **options)


def structured(system_prompt: str, content: str, schema):
    """One structured-output call. Groq has to follow the schema. Returns a schema object."""
    first, second = (
        groq.with_structured_output(schema, method="json_schema", strict=True) for groq in (model(), model(max_tokens=MORE_ROOM))
    )
    return send(first.with_fallbacks([second], exceptions_to_handle=(BadRequestError,)), _messages(system_prompt, content))


def say(system_prompt: str, content: str) -> str:
    """One plain-text call."""
    text = send(model(), _messages(system_prompt, content)).text.strip()
    if not text:
        raise RuntimeError("model returned no text")
    return text


def send(runnable, request):
    """Run a LangChain model, chain, or agent. Any Groq error becomes a RuntimeError, which the live lookups carry on from."""
    try:
        return runnable.invoke(request)
    except RateLimitError as error:
        print(f"[groq] {error}", flush=True)
        raise RuntimeError("Groq's free limit is used up for now. Wait a few minutes and try again.") from error
    except GroqError as error:
        raise RuntimeError(f"Groq could not answer: {error}") from error


def _messages(system_prompt: str, content: str) -> list[tuple[str, str]]:
    return [("system", system_prompt), ("user", content)]
