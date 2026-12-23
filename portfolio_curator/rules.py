"""Deterministic rules: exclusions, recency, tiers and actions. No model involved."""

from __future__ import annotations

import re
from datetime import datetime

from portfolio_curator.config import Config
from portfolio_curator.models import Action, RepoSnapshot, Tier
from portfolio_curator.schema import RESERVED_SLUGS

RECENT_DAYS = 30
SEMI_RECENT_DAYS = 180


def exclusion_reason(meta: dict, config: Config) -> str | None:
    name = meta["name"]
    filters = config.filters
    if filters.exclude_forks and meta.get("isFork"):
        return "fork"
    if filters.exclude_archived and meta.get("isArchived"):
        return "archived"
    if name in filters.exclude_repos:
        return "excluded in config"
    for pattern in filters.exclude_name_patterns:
        if re.search(pattern, name):
            return f"name matches {pattern} (course exercise or dotfiles)"
    return None


def is_publishable(meta: dict, config: Config) -> bool:
    return not meta.get("isPrivate") or meta["name"] in config.filters.private_allowlist


def recency_score(pushed_at: str, now: datetime) -> int:
    pushed = datetime.fromisoformat(pushed_at.replace("Z", "+00:00"))
    age_days = (now - pushed).days
    if age_days <= RECENT_DAYS:
        return 2
    if age_days <= SEMI_RECENT_DAYS:
        return 1
    return 0


def homepage_shipped_score(repo: RepoSnapshot) -> int:
    """2 when the repo links an http(s) homepage: a live site is shipped end to end.

    The model often ignores the homepage in metadata and scores such repos 1, so
    this rule sets a floor; the Judge keeps the higher of rule and model scores.
    """
    homepage = (repo.homepage or "").strip()
    return 2 if homepage.startswith(("https://", "http://")) else 0


# Counts of tests, golden cases or validation checks say nothing to a reader (Renzo's call,
# Dec 2026). Outcome numbers only. "A/B test" and "t-test" are analysis, so not matched.
_TEST_COUNT_PATTERN = re.compile(
    r"\b(unit|integration|e2e|end-to-end) tests?\b|\btests? (pass|passing|passed)\b"
    r"|\bpassing tests\b|\btest (cases?|suites?)\b|\bgolden\b|\bvalidation checks?\b"
    r"|\bchecks? pass|\bassertions?\b|\bpytest\b|^\s*tests?\s*$",
    re.IGNORECASE,
)


def is_test_count_metric(label: str, value: str) -> bool:
    return bool(
        _TEST_COUNT_PATTERN.search(label) or _TEST_COUNT_PATTERN.search(value)
    )


# Story headings shown to the Writer as examples of the style. Examples, not a menu:
# a draft that reuses one is sent back (fact_checker).
EXAMPLE_HEADINGS = ("The line at 31 nights", "What it can't show")


def heading_key(text: str) -> str:
    """Comparable form of a heading: case, punctuation, apostrophes and spacing ignored."""
    text = text.lower().replace("’", "'").replace("cannot", "can't")
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", text).replace("'", "").split())


def featured_allowed(scores: dict) -> bool:
    """Featured is the costliest mistake: require full 'shipped' and one sourced number."""
    return scores["shipped"].score == 2 and scores["numbers_with_source"].score >= 1


def tier_for(total: int, config: Config) -> Tier:
    if total >= config.tiers.featured:
        return "featured"
    if total >= config.tiers.standard:
        return "standard"
    if total >= config.tiers.archive:
        return "archive"
    return "skip"


def action_for(repo: RepoSnapshot, tier: Tier) -> Action:
    """What the Publisher may do. Hand-written entries are never overwritten."""
    if not repo.publishable:
        return "none"
    if repo.private and not live_link(repo):
        return "none"  # nothing a visitor could open
    existing = repo.existing_entry
    if existing is not None:
        if existing.get("source") != "agent":
            return "keep"
        return "keep" if tier == "skip" else "update"
    return "none" if tier == "skip" else "create"


def live_link(repo: RepoSnapshot) -> str | None:
    homepage = (repo.homepage or "").strip()
    return homepage if homepage.startswith("https://") else None


def links_for(repo: RepoSnapshot) -> dict[str, str]:
    """What a visitor can open. A private repo's code link would be a dead end, so it has none."""
    links = {"live": live_link(repo), "repo": None if repo.private else repo.url}
    return {name: url for name, url in links.items() if url}


def _same_page(url: str | None) -> str:
    return re.sub(r"^https?://(www\.)?", "", (url or "").strip().lower()).rstrip("/")


def find_entry(meta: dict, entries: list[dict]) -> dict | None:
    """The site's entry for a repo: by its code link, its live link, or its slug.

    Several hand-written entries have no code link. Matching only on that link would
    treat their repos as new and overwrite the entry.
    """
    wanted = {_same_page(meta["url"]), _same_page(meta.get("homepageUrl"))} - {""}
    for entry in entries:
        links = entry.get("links", {})
        if wanted & {_same_page(links.get("repo")), _same_page(links.get("live"))}:
            return entry
    slug = slug_for(meta["name"])
    return next((entry for entry in entries if entry.get("slug") == slug), None)


def slug_for(repo_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", repo_name.lower()).strip("-") or "project"
    # The site reserves its section anchors (schema.RESERVED_SLUGS) for itself.
    return f"{slug}-project" if slug in RESERVED_SLUGS else slug
