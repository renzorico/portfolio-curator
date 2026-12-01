"""Scout: list repos and gather metadata with `gh`. No model."""

from __future__ import annotations

import json
import time
from datetime import datetime

from langchain_core.runnables import RunnableConfig

from portfolio_curator import rules
from portfolio_curator.models import RepoSnapshot
from portfolio_curator.runtime import Runtime, get_runtime

PROJECTS_DIR = "content/projects"


def load_existing_entries(runtime: Runtime) -> list[dict]:
    """Current entries on the portfolio's base branch, read through the API (no checkout needed)."""
    config = runtime.config
    entries = []
    for item in runtime.github.list_dir(
        config.portfolio_repo, PROJECTS_DIR, config.base_branch
    ):
        if item.get("type") == "file" and item["name"].endswith(".json"):
            text = runtime.github.file_text(
                config.portfolio_repo, item["path"], config.base_branch
            )
            if text:
                entries.append(json.loads(text))
    return entries


def _pushed_after(meta: dict, start: datetime) -> bool:
    pushed = meta.get("pushedAt")
    return (
        bool(pushed) and datetime.fromisoformat(pushed.replace("Z", "+00:00")) >= start
    )


def _select(all_repos: list[dict], runtime: Runtime) -> list[dict]:
    if runtime.explicit_repos is not None:
        wanted = {name.split("/")[-1] for name in runtime.explicit_repos}
        return [meta for meta in all_repos if meta["name"] in wanted]
    selected = [meta for meta in all_repos if _pushed_after(meta, runtime.window_start)]
    if runtime.only_repos is not None:
        selected = [meta for meta in selected if meta["name"] in runtime.only_repos]
    return selected


def _snapshot(
    meta: dict, runtime: Runtime, entries_by_repo: dict[str, dict]
) -> RepoSnapshot:
    config = runtime.config
    snapshot = RepoSnapshot(
        full_name=meta["nameWithOwner"],
        name=meta["name"],
        url=meta["url"],
        private=meta["isPrivate"],
        publishable=rules.is_publishable(meta, config),
        fork=meta["isFork"],
        archived=meta["isArchived"],
        pushed_at=meta["pushedAt"],
        homepage=meta.get("homepageUrl") or None,
        description=meta.get("description") or None,
        topics=[topic["name"] for topic in meta.get("repositoryTopics") or []],
        excluded_reason=rules.exclusion_reason(meta, config),
        existing_entry=entries_by_repo.get(meta["url"].lower()),
    )
    if snapshot.excluded_reason:
        return snapshot  # don't spend API calls on repos the rules already skip

    github = runtime.github
    readme = github.readme(snapshot.full_name)
    since = runtime.window_start.isoformat().replace("+00:00", "Z")
    return snapshot.model_copy(
        update={
            "readme_path": readme[0] if readme else None,
            "readme": readme[1] if readme else None,
            "languages": github.languages(snapshot.full_name),
            "commits_total": github.commit_count(snapshot.full_name),
            "commits_in_window": github.commit_count(snapshot.full_name, since),
            "contributors": github.contributor_count(
                snapshot.full_name, frozenset(config.filters.ignore_contributors)
            ),
            "head_sha": github.head_sha(snapshot.full_name),
        }
    )


def scout(state: dict, config: RunnableConfig) -> dict:
    runtime = get_runtime(config)
    started = time.perf_counter()
    runtime.existing_entries = load_existing_entries(runtime)
    entries_by_repo = {
        entry["links"]["repo"].lower(): entry
        for entry in runtime.existing_entries
        if entry.get("links", {}).get("repo")
    }
    all_repos = runtime.github.list_repos(runtime.config.owner)
    selected = sorted(_select(all_repos, runtime), key=lambda meta: meta["name"])
    repos = [_snapshot(meta, runtime, entries_by_repo) for meta in selected]
    runtime.telemetry.record_node_time("scout", time.perf_counter() - started)
    return {"repos": repos}
