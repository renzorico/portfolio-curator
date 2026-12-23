"""Cut one text down to the site's limit, with nothing else to distract the model.

Asked to fix a whole draft, a model tends to repeat a long sentence word for word, and
a project used to be dropped over a few characters.
"""

from __future__ import annotations

from pydantic import BaseModel

from portfolio_curator.runtime import Runtime
from portfolio_curator.schema import js_length
from portfolio_curator.untrusted import numbers_in

NODE = "writer"  # telemetry: part of the Writer stage
ATTEMPTS = 2
TARGET = 0.75

SYSTEM_PROMPT = """You shorten one text for a portfolio. Keep its meaning, its voice and its
language. Drop clauses, lists and adjectives. Never add a fact, a name or a number."""


class Shorter(BaseModel):
    text: str


def shorten(text: str, cap: int, model: str, runtime: Runtime) -> str:
    """The same text within `cap`, or the original when the model can't: the checks reject it."""
    current = text
    for _attempt in range(ATTEMPTS):
        answer = runtime.models.structured(
            node=NODE,
            model=model,
            system=SYSTEM_PROMPT,
            user=f"At most {int(cap * TARGET)} characters: {current}",
            schema=Shorter,
        )
        current = " ".join(answer.text.split()) or text
        if js_length(current) <= cap and numbers_in(current) <= numbers_in(text):
            return current
    return text
