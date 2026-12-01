"""Environment handling for subprocesses, so tokens only reach the process that needs them."""

from __future__ import annotations

import os

# Never passed to a subprocess unless a caller adds them back on purpose.
SENSITIVE_ENV_KEYS = frozenset(
    {
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "GH_ENTERPRISE_TOKEN",
        "GITHUB_ENTERPRISE_TOKEN",
        "CURATOR_GIT_TOKEN",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    }
)


def scrubbed_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """A copy of os.environ without credentials, plus `extra`."""
    env = {
        key: value for key, value in os.environ.items() if key not in SENSITIVE_ENV_KEYS
    }
    env["GH_PROMPT_DISABLED"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    if extra:
        env.update(extra)
    return env
