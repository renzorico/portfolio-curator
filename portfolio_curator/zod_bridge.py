"""Run terminal-portfolio's zod schema from Python, through Node."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

from portfolio_curator.safe_env import scrubbed_env

SCHEMA_RELATIVE_PATH = Path("lib") / "project-schema.ts"
NODE_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class ZodResult:
    ok: bool
    issues: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class ZodReport:
    enums: dict
    results: list[ZodResult]
    fields: list[str] = field(default_factory=list)

    @property
    def supports_drawing(self) -> bool:
        return self.enums.get("pens") is not None

    @property
    def schema_version(self) -> int:
        """1: five fixed prose fields. 2: `story` sections + `headline`. 3: 2 plus `look`."""
        if "look" in self.fields:
            return 3
        return 2 if "story" in self.fields else 1


class ZodBridgeError(RuntimeError):
    pass


def validate_with_zod(checkout: Path, entries: list[dict]) -> ZodReport:
    """Validate `entries` with the zod schema in `checkout` (needs node + its node_modules)."""
    schema_path = checkout / SCHEMA_RELATIVE_PATH
    if not schema_path.is_file():
        raise ZodBridgeError(f"schema not found: {schema_path}")
    script = files("portfolio_curator") / "js" / "validate.mjs"
    completed = subprocess.run(
        ["node", "--no-warnings", str(script), str(schema_path)],
        input=json.dumps({"entries": entries}),
        capture_output=True,
        text=True,
        timeout=NODE_TIMEOUT_SECONDS,
        env=scrubbed_env(),
        check=False,
    )
    if completed.returncode != 0:
        raise ZodBridgeError(
            f"zod validation failed to run: {completed.stderr.strip()[:500]}"
        )
    payload = json.loads(completed.stdout)
    return ZodReport(
        enums=payload["enums"],
        fields=payload.get("fields", []),
        results=[
            ZodResult(ok=r["ok"], issues=r.get("issues", []))
            for r in payload["results"]
        ],
    )
