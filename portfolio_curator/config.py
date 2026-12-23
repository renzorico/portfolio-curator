"""Typed configuration loaded from config.toml."""

from __future__ import annotations

import tomllib
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class KeychainConfig(_Strict):
    read_service: str
    write_service: str
    account: str


class FilterConfig(_Strict):
    exclude_forks: bool = True
    exclude_archived: bool = False
    exclude_name_patterns: list[str]
    exclude_repos: list[str]
    private_allowlist: list[str]
    ignore_contributors: list[str] = []


class ModelConfig(_Strict):
    analyst: str
    judge: str
    writer: str
    designer: str
    fact_checker: str


class OllamaConfig(_Strict):
    base_url: str
    num_ctx: int
    num_predict: int
    temperature: float
    request_timeout_seconds: int

    @field_validator("base_url")
    @classmethod
    def _loopback_only(cls, value: str) -> str:
        host = urlparse(value).hostname
        if host not in LOOPBACK_HOSTS:
            raise ValueError(
                "Ollama must be reached on 127.0.0.1; remote model hosts are not allowed"
            )
        return value


class LimitConfig(_Strict):
    readme_max_chars: int
    max_claims: int
    max_metrics: int
    max_writer_revisions: int


class TierConfig(_Strict):
    featured: int
    standard: int
    archive: int


class TracingConfig(_Strict):
    enabled: bool
    collector_endpoint: str
    project: str


class Config(_Strict):
    owner: str
    portfolio_repo: str
    base_branch: str
    branch_prefix: str
    workdir: str
    lookback_days: int
    keychain: KeychainConfig
    filters: FilterConfig
    models: ModelConfig
    ollama: OllamaConfig
    limits: LimitConfig
    tiers: TierConfig
    tracing: TracingConfig

    @property
    def workdir_path(self) -> Path:
        path = Path(self.workdir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def portfolio_name(self) -> str:
        return self.portfolio_repo.split("/", 1)[1]


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    with path.open("rb") as handle:
        return Config.model_validate(tomllib.load(handle))
