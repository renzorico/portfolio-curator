"""Read GitHub tokens from the macOS Keychain at runtime.

Tokens are held in memory only, passed to `gh`/`git` through the child
process environment, and never written to disk, logs, traces or errors.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

from portfolio_curator.safe_env import scrubbed_env

SECURITY_BIN = "/usr/bin/security"


class KeychainError(RuntimeError):
    pass


@dataclass(frozen=True)
class Secret:
    """A token that does not print itself."""

    _value: str

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Secret(***)"

    __str__ = __repr__


def read_token(service: str, account: str) -> Secret:
    completed = subprocess.run(
        [SECURITY_BIN, "find-generic-password", "-s", service, "-a", account, "-w"],
        capture_output=True,
        text=True,
        env=scrubbed_env(),
        check=False,
    )
    token = completed.stdout.strip()
    if completed.returncode != 0 or not token:
        # stderr from `security` never contains the secret; keep it out anyway.
        raise KeychainError(
            f"no Keychain item for service '{service}', account '{account}'. "
            "See README > Setup > GitHub tokens."
        )
    return Secret(token)


def has_token(service: str, account: str) -> bool:
    completed = subprocess.run(
        [SECURITY_BIN, "find-generic-password", "-s", service, "-a", account],
        capture_output=True,
        env=scrubbed_env(),
        check=False,
    )
    return completed.returncode == 0
