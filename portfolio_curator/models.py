"""Data passed between nodes. Model-facing output schemas live next to each node."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Tier = Literal["featured", "standard", "archive", "skip"]
Action = Literal["create", "update", "keep", "none"]


class RepoSnapshot(BaseModel):
    """What the Scout gathered for one repo. Everything here is GitHub metadata or raw README."""

    full_name: str
    name: str
    url: str
    private: bool
    publishable: bool  # public, or private and allowlisted
    fork: bool
    archived: bool
    pushed_at: str
    homepage: str | None = None
    description: str | None = None
    topics: list[str] = Field(default_factory=list)
    languages: dict[str, int] = Field(default_factory=dict)
    commits_total: int = 0
    commits_in_window: int = 0
    contributors: int = 0
    head_sha: str | None = None
    readme_path: str | None = None
    readme: str | None = None
    excluded_reason: str | None = None
    existing_entry: dict | None = (
        None  # current content/projects entry for this repo, if any
    )


class Claim(BaseModel):
    id: str
    field: str
    text: str
    quote: str
    line: int


class MetricClaim(BaseModel):
    id: str
    label: str
    value: str
    quote: str
    line: int


class RepoFacts(BaseModel):
    repo: str
    title: str
    one_liner: str
    category: str
    stack: list[str]
    claims: list[Claim]
    metrics: list[MetricClaim]
    readme_truncated: bool = False
    injection_flags: list[str] = Field(default_factory=list)


class CriterionScore(BaseModel):
    score: int
    reason: str
    by: Literal["model", "rule"]


class Decision(BaseModel):
    repo: str
    tier: Tier
    action: Action
    total: int
    scores: dict[str, CriterionScore]
    reason: str


class FieldDraft(BaseModel):
    text: str
    cites: list[str]


class Draft(BaseModel):
    repo: str
    revision: int
    entry: dict  # a terminal-portfolio Project, as JSON
    fields: dict[str, FieldDraft]
    metric_ids: list[str]


class Rejection(BaseModel):
    repo: str
    stage: Literal["analyst", "writer"]
    item: str  # claim id, metric id or field name
    text: str
    reason: str


class FactCheck(BaseModel):
    repo: str
    verified_claim_ids: list[str]
    verified_metric_ids: list[str]
    rejections: list[Rejection]
    draft_ok: bool
    feedback: list[str]
