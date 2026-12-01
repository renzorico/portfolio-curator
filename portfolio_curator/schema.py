"""Pydantic port of terminal-portfolio's `lib/project-schema.ts` (zod).

The zod schema is the source of truth. This port lets the Writer validate
entries without a Node round trip on every draft. `tests/test_schema_parity.py`
runs the real zod schema on the same fixtures and fails if the two disagree,
and the Publisher still validates every entry with zod and runs the site's
build before a pull request is opened.
"""

from __future__ import annotations

import re
from typing import Literal, get_args
from urllib.parse import urlparse

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

ProjectTier = Literal["featured", "standard", "archive"]
ProjectCategory = Literal["ai-systems", "ml", "analysis", "data-engineering", "product"]
ProjectStatus = Literal["live", "maintained", "archived"]
EntrySource = Literal["manual", "agent"]
DrawingPen = Literal[
    "ochre", "olive", "green", "teal", "blue", "indigo", "violet", "magenta"
]
DrawingMotif = Literal[
    "distribution",
    "commit-graph",
    "dot-map",
    "diff",
    "block-plan",
    "corpus",
    "ballot",
    "timeline",
    "buffer",
]

PROJECT_TIERS: tuple[str, ...] = get_args(ProjectTier)
PROJECT_CATEGORIES: tuple[str, ...] = get_args(ProjectCategory)
PROJECT_STATUSES: tuple[str, ...] = get_args(ProjectStatus)
ENTRY_SOURCES: tuple[str, ...] = get_args(EntrySource)
DRAWING_PENS: tuple[str, ...] = get_args(DrawingPen)
DRAWING_MOTIFS: tuple[str, ...] = get_args(DrawingMotif)

SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# Per-field length caps (UTF-16 units, as zod counts). Agreed with the site in
# Dec 2026; the site's zod schema may lag behind, and stricter here is safe.
FIELD_MAX_LENGTHS: dict[str, int] = {
    "summary": 120,
    "role": 90,
    "problem": 140,
    "data": 140,
    "approach": 180,
    "challenge": 140,
    "result": 160,
}
SUMMARY_MAX_LENGTH = FIELD_MAX_LENGTHS["summary"]
STACK_MAX_ITEMS = 8


def js_length(text: str) -> int:
    """String length as JavaScript counts it (UTF-16 code units), which is what zod's max() uses."""
    return len(text.encode("utf-16-le")) // 2


def _check_url(value: str) -> str:
    # zod's .url() accepts anything `new URL()` parses. The curator only ever
    # writes http(s) URLs taken from GitHub metadata, so this is deliberately
    # stricter: everything it accepts, zod accepts too.
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Invalid url")
    return value


def _non_empty(value: str) -> str:
    if js_length(value) < 1:
        raise ValueError("String must contain at least 1 character(s)")
    return value


class Metric(BaseModel):
    model_config = ConfigDict(extra="ignore")  # zod object() strips unknown keys

    label: str
    value: str
    source: str

    _non_empty_fields = field_validator("label", "value", "source")(_non_empty)


class Drawing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pen: DrawingPen
    motif: DrawingMotif
    scene: str | None = None

    @field_validator("scene")
    @classmethod
    def _scene_is_slug(cls, value: str | None) -> str | None:
        if value is not None and not SLUG_PATTERN.match(value):
            raise ValueError("scene must be kebab-case")
        return value


class Links(BaseModel):
    model_config = ConfigDict(extra="ignore")

    live: str | None = None
    repo: str | None = None

    @field_validator("live", "repo")
    @classmethod
    def _valid_url(cls, value: str | None) -> str | None:
        return None if value is None else _check_url(value)

    @model_validator(mode="after")
    def _at_least_one(self) -> Links:
        if not (self.live or self.repo):
            raise ValueError("at least one link is required")
        return self


class Project(BaseModel):
    """One file in terminal-portfolio's content/projects/."""

    model_config = ConfigDict(extra="forbid")

    slug: str
    title: str
    tier: ProjectTier
    category: ProjectCategory
    order: int = Field(ge=0, strict=True)
    summary: str
    role: str
    problem: str
    data: str
    approach: str
    challenge: str
    result: str
    metrics: list[Metric] = Field(default_factory=list)
    drawing: Drawing | None = None
    stack: list[str] = Field(min_length=1, max_length=STACK_MAX_ITEMS)
    links: Links
    status: ProjectStatus
    updatedAt: str  # noqa: N815 - field name is the JSON contract
    source: EntrySource

    _non_empty_fields = field_validator("title")(_non_empty)

    @field_validator("slug")
    @classmethod
    def _slug(cls, value: str) -> str:
        if not SLUG_PATTERN.match(value):
            raise ValueError("slug must be kebab-case")
        return value

    @field_validator(*FIELD_MAX_LENGTHS)
    @classmethod
    def _capped_text(cls, value: str, info: ValidationInfo) -> str:
        cap = FIELD_MAX_LENGTHS[info.field_name]
        if not 1 <= js_length(value) <= cap:
            raise ValueError(f"{info.field_name} must be 1-{cap} characters")
        return value

    @field_validator("stack")
    @classmethod
    def _stack_items(cls, value: list[str]) -> list[str]:
        for item in value:
            _non_empty(item)
        return value

    @field_validator("updatedAt")
    @classmethod
    def _date(cls, value: str) -> str:
        if not ISO_DATE_PATTERN.match(value):
            raise ValueError("updatedAt must be YYYY-MM-DD")
        return value

    def to_json_dict(self) -> dict:
        """Serialise in the same key order the site's hand-written entries use."""
        return self.model_dump(mode="json", exclude_none=True)
