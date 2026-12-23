"""Pydantic port of terminal-portfolio's `lib/project-schema.ts` (zod).

The zod schema is the source of truth. This port lets the Writer validate
entries without a Node round trip on every draft. `tests/test_schema_parity.py`
runs the real zod schema on the same fixtures and fails if the two disagree,
and the Publisher still validates every entry with zod and runs the site's
build before a pull request is opened.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Annotated, Literal, get_args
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

PaletteName = Literal[
    "lagoon",
    "lilac",
    "lemon",
    "cherry",
    "sky",
    "petrol",
    "rose",
    "mint",
    "cocoa",
    "apricot",
]

PALETTE_NAMES: tuple[str, ...] = get_args(PaletteName)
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

# Schema version 2 (Dec 2026, terminal-portfolio feat/one-screen): the five prose
# fields become 2-3 `story` sections with project-specific headings, plus an
# optional `headline` metric; `drawing` keeps only `pen`.
V2_FIELD_MAX_LENGTHS: dict[str, int] = {"summary": 120, "role": 90}
STORY_HEADING_MAX_LENGTH = 40
STORY_TEXT_MAX_LENGTH = 220
STORY_MIN_ITEMS = 2
STORY_MAX_ITEMS = 3
TITLE_MAX_LENGTH = 60
METRICS_MAX_ITEMS = 4
METRIC_MAX_LENGTHS: dict[str, int] = {"label": 110, "value": 24, "source": 160}
# Schema version 3 (Dec 2026): version 2 plus an optional `look`, which dresses a
# project the site has no hand-made drawing for.
LOOK_MAX_LENGTHS: dict[str, int] = {"teaser": 70, "hook": 170}
FIGURE_LABEL_MAX_LENGTH = 80
FIGURE_STEP_MAX_LENGTH = 24
FIGURE_MIN_STEPS = 3
FIGURE_MAX_STEPS = 5
FIGURE_COMPARE_MAX_ITEMS = 5
# Section anchors the page uses; a project slug may not take one.
RESERVED_SLUGS = frozenset(
    {
        "top",
        "more",
        "about",
        "updates",
        "results",
        "evals",
        "schedule",
        "notes",
        "main",
        "index",
        "contact",
    }
)

# Cap for any draft text, keyed by the last part of its field key
# ("summary", "problem", "story.2.heading", "story.2.text").
_TEXT_CAPS = FIELD_MAX_LENGTHS | LOOK_MAX_LENGTHS | {
    "title": TITLE_MAX_LENGTH,  # a version 2 cap; harmless for version 1
    "heading": STORY_HEADING_MAX_LENGTH,
    "text": STORY_TEXT_MAX_LENGTH,
}


def text_cap(field_key: str) -> int | None:
    return _TEXT_CAPS.get(field_key.rsplit(".", 1)[-1])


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


class MetricV2(Metric):
    @field_validator("label", "value", "source")
    @classmethod
    def _metric_caps(cls, value: str, info: ValidationInfo) -> str:
        return _capped(value, info.field_name, METRIC_MAX_LENGTHS[info.field_name])


def metric_fits(label: str, value: str) -> bool:
    """Whether a metric's label and value fit the version 2 caps (source is built in code)."""
    caps = METRIC_MAX_LENGTHS
    return 1 <= js_length(label) <= caps["label"] and 1 <= js_length(value) <= caps["value"]


class LinksV2(Links):
    @field_validator("live", "repo")
    @classmethod
    def _https_only(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith("https://"):
            raise ValueError("must be an https:// link")
        return value


def _calendar_date(value: str) -> str:
    try:
        date.fromisoformat(value)
    except ValueError as error:
        raise ValueError("must be a real calendar date") from error
    return value


class DrawingV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pen: DrawingPen


class StoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heading: str
    text: str

    @field_validator("heading")
    @classmethod
    def _heading(cls, value: str) -> str:
        return _capped(value, "heading", STORY_HEADING_MAX_LENGTH)

    @field_validator("text")
    @classmethod
    def _text(cls, value: str) -> str:
        return _capped(value, "text", STORY_TEXT_MAX_LENGTH)


def _capped(value: str, name: str, cap: int) -> str:
    if not 1 <= js_length(value) <= cap:
        raise ValueError(f"{name} must be 1-{cap} characters")
    return value


class _ProjectRules(BaseModel):
    """Validators shared by both schema versions (fields are declared per version)."""

    model_config = ConfigDict(extra="forbid")

    _non_empty_fields = field_validator("title", check_fields=False)(_non_empty)

    @field_validator("slug", check_fields=False)
    @classmethod
    def _slug(cls, value: str) -> str:
        if not SLUG_PATTERN.match(value):
            raise ValueError("slug must be kebab-case")
        return value

    @field_validator("stack", check_fields=False)
    @classmethod
    def _stack_items(cls, value: list[str]) -> list[str]:
        for item in value:
            _non_empty(item)
        return value

    @field_validator("updatedAt", check_fields=False)
    @classmethod
    def _date(cls, value: str) -> str:
        if not ISO_DATE_PATTERN.match(value):
            raise ValueError("updatedAt must be YYYY-MM-DD")
        return value

    def to_json_dict(self) -> dict:
        """Serialise in the same key order the site's hand-written entries use."""
        return self.model_dump(mode="json", exclude_none=True)


class Project(_ProjectRules):
    """One file in terminal-portfolio's content/projects/ (schema version 1)."""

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

    @field_validator(*FIELD_MAX_LENGTHS)
    @classmethod
    def _capped_text(cls, value: str, info: ValidationInfo) -> str:
        return _capped(value, info.field_name, FIELD_MAX_LENGTHS[info.field_name])


class ProjectV2(_ProjectRules):
    """One file in terminal-portfolio's content/projects/ (schema version 2)."""

    slug: str
    title: str
    tier: ProjectTier
    category: ProjectCategory
    order: int = Field(ge=0, strict=True)
    summary: str
    role: str
    story: list[StoryItem] = Field(min_length=STORY_MIN_ITEMS, max_length=STORY_MAX_ITEMS)
    headline: MetricV2 | None = None
    metrics: list[MetricV2] = Field(default_factory=list, max_length=METRICS_MAX_ITEMS)
    drawing: DrawingV2 | None = None
    stack: list[str] = Field(min_length=1, max_length=STACK_MAX_ITEMS)
    links: LinksV2
    status: ProjectStatus
    updatedAt: str  # noqa: N815 - field name is the JSON contract
    source: EntrySource

    @field_validator(*V2_FIELD_MAX_LENGTHS)
    @classmethod
    def _capped_text(cls, value: str, info: ValidationInfo) -> str:
        return _capped(value, info.field_name, V2_FIELD_MAX_LENGTHS[info.field_name])

    @field_validator("title")
    @classmethod
    def _title_cap(cls, value: str) -> str:
        return _capped(value, "title", TITLE_MAX_LENGTH)

    @field_validator("slug")
    @classmethod
    def _not_reserved(cls, value: str) -> str:
        if value in RESERVED_SLUGS:
            raise ValueError("slug is reserved for a page section")
        return value

    @field_validator("updatedAt")
    @classmethod
    def _real_date(cls, value: str) -> str:
        return _calendar_date(value)


class _Quantity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    shown: str
    value: float = Field(gt=0, strict=True, allow_inf_nan=False)

    @field_validator("label")
    @classmethod
    def _label(cls, value: str) -> str:
        return _capped(value, "label", FIGURE_LABEL_MAX_LENGTH)

    @field_validator("shown")
    @classmethod
    def _shown(cls, value: str) -> str:
        return _capped(value, "shown", METRIC_MAX_LENGTHS["value"])


class CrowdFigure(_Quantity):
    kind: Literal["crowd"]


class ShareFigure(_Quantity):
    kind: Literal["share"]
    value: float = Field(gt=0, le=100, strict=True)


class CompareFigure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["compare"]
    items: list[_Quantity] = Field(min_length=2, max_length=FIGURE_COMPARE_MAX_ITEMS)


class StepsFigure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["steps"]
    steps: list[str] = Field(min_length=FIGURE_MIN_STEPS, max_length=FIGURE_MAX_STEPS)

    @field_validator("steps")
    @classmethod
    def _steps(cls, value: list[str]) -> list[str]:
        return [_capped(step, "step", FIGURE_STEP_MAX_LENGTH) for step in value]


Figure = Annotated[
    CrowdFigure | ShareFigure | CompareFigure | StepsFigure, Field(discriminator="kind")
]


class Look(BaseModel):
    """Colours, words and drawing for a project the site has no hand-made drawing for."""

    model_config = ConfigDict(extra="forbid")

    palette: PaletteName
    teaser: str
    hook: str
    figure: Figure | None = None

    @field_validator("teaser", "hook")
    @classmethod
    def _texts(cls, value: str, info: ValidationInfo) -> str:
        return _capped(value, info.field_name, LOOK_MAX_LENGTHS[info.field_name])


class ProjectV3(ProjectV2):
    """One file in terminal-portfolio's content/projects/ (schema version 3)."""

    look: Look | None = None


def project_model(schema_version: int) -> type[Project] | type[ProjectV2]:
    return {1: Project, 2: ProjectV2, 3: ProjectV3}[schema_version]
