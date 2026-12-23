"""Per-run dependencies shared by nodes through LangGraph's `configurable`."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from langchain_core.runnables import RunnableConfig

from portfolio_curator.config import Config
from portfolio_curator.github import GitHubClient
from portfolio_curator.keychain import Secret
from portfolio_curator.llm import LocalModels, Telemetry

RUNTIME_KEY = "curator_runtime"


@dataclass
class Runtime:
    config: Config
    github: GitHubClient
    models: LocalModels
    telemetry: Telemetry
    started_at: datetime
    publish: bool = True  # False: dry run (files written locally, no git, no PR)
    open_pr: bool = True
    explicit_repos: list[str] | None = (
        None  # eval mode: these repos, ignoring the date window
    )
    only_repos: list[str] | None = None  # weekly run restricted to these names
    write_token: Secret | None = None
    existing_entries: list[dict] = field(default_factory=list)
    site_checkout: Path | None = None  # what entries are validated against
    schema_version: int = 1  # the site's entry shape on the base branch (site.py)

    @property
    def run_date(self) -> str:
        return self.started_at.date().isoformat()

    @property
    def window_start(self) -> datetime:
        return self.started_at - timedelta(days=self.config.lookback_days)


def get_runtime(config: RunnableConfig) -> Runtime:
    return config["configurable"][RUNTIME_KEY]


def utc_now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)
