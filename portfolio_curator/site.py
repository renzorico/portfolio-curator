"""The local terminal-portfolio checkout the curator validates and builds against.

Every run starts by syncing it to the base branch, then reads which entry shape
the site's zod schema expects, so the Writer follows the schema that is live on
master without anyone flipping a flag when the site changes.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
from pathlib import Path

from portfolio_curator.config import Config
from portfolio_curator.safe_env import scrubbed_env
from portfolio_curator.zod_bridge import validate_with_zod

log = logging.getLogger("portfolio_curator")

BUILD_TIMEOUT_SECONDS = 900
GIT_TIMEOUT_SECONDS = 300
NODE_ENV = {"NEXT_TELEMETRY_DISABLED": "1", "CI": "1"}


class CheckoutError(RuntimeError):
    pass


def run(
    args: list[str],
    cwd: Path,
    *,
    timeout: int = GIT_TIMEOUT_SECONDS,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        args,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=scrubbed_env(extra_env),
        check=False,
    )
    if completed.returncode != 0:
        # Output of git/npm never contains the token (it is only in the env), but keep it short.
        raise CheckoutError(
            f"{' '.join(args[:3])} failed: {completed.stderr.strip()[-800:]}"
        )
    return completed


def sync_checkout(config: Config) -> Path:
    """Clone or update the checkout and leave it clean at origin/<base_branch>, detached."""
    checkout = config.workdir_path
    if not (checkout / ".git").is_dir():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        run(
            [
                "git",
                "clone",
                f"https://github.com/{config.portfolio_repo}.git",
                str(checkout),
            ],
            cwd=checkout.parent,
        )
    run(["git", "fetch", "--prune", "origin"], cwd=checkout)
    run(["git", "reset", "--hard"], cwd=checkout)
    run(["git", "clean", "-fdx", "-e", "node_modules"], cwd=checkout)
    run(["git", "checkout", "--detach", f"origin/{config.base_branch}"], cwd=checkout)
    install_dependencies(checkout)
    return checkout


def install_dependencies(checkout: Path) -> None:
    """`npm ci` when node_modules is missing or package-lock.json changed since the last install."""
    lock_hash = hashlib.sha256((checkout / "package-lock.json").read_bytes()).hexdigest()
    marker = checkout / "node_modules" / ".curator-lock-sha256"
    if marker.is_file() and marker.read_text() == lock_hash:
        return
    run(
        ["npm", "ci", "--no-audit", "--no-fund"],
        cwd=checkout,
        timeout=BUILD_TIMEOUT_SECONDS,
        extra_env=NODE_ENV,
    )
    marker.write_text(lock_hash)


def detect_schema_version(checkout: Path) -> int:
    version = validate_with_zod(checkout, []).schema_version
    log.info("site schema on the base branch: version %d", version)
    return version
