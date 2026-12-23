"""The run log written to terminal-portfolio's content/runs/<YYYY-MM-DD>.json.

This is a public contract: the site's "How this site updates itself" sheet
reads it. Change it only by bumping SCHEMA_VERSION and documenting the change
in README.md > Output formats. Private repos never appear by name.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from portfolio_curator.llm import Telemetry
from portfolio_curator.models import Decision, Rejection, RepoSnapshot

SCHEMA_VERSION = 1
PRIVATE_LABEL = "private repo"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RepoSeen(_Model):
    repo: str  # "owner/name", or "private repo"
    private: bool
    pushedAt: str  # noqa: N815
    commitsInWindow: int  # noqa: N815
    excluded: str | None  # rule that excluded it, if any


class Score(_Model):
    score: int
    max: int
    by: str  # "model" or "rule"
    reason: str


class DecisionEntry(_Model):
    repo: str
    tier: str  # featured | standard | archive | skip
    action: str  # create | update | keep | none
    total: int
    scores: dict[str, Score]
    reason: str
    slug: str | None  # entry written, if any


class RejectedClaim(_Model):
    repo: str
    stage: str  # analyst | writer
    item: str
    text: str
    reason: str


class NodeEntry(_Model):
    node: str
    model: str | None  # null for nodes without a model
    seconds: float
    modelSeconds: float  # noqa: N815
    calls: int
    promptTokens: int  # noqa: N815
    completionTokens: int  # noqa: N815


class BuildEntry(_Model):
    ok: bool
    seconds: float


class RunLog(_Model):
    schemaVersion: int  # noqa: N815
    runDate: str  # noqa: N815
    startedAt: str  # noqa: N815
    finishedAt: str  # noqa: N815
    durationSeconds: float  # noqa: N815
    window: dict[str, str]
    reposSeen: list[RepoSeen]  # noqa: N815
    decisions: list[DecisionEntry]
    rejectedClaims: list[RejectedClaim]  # noqa: N815
    nodes: list[NodeEntry]
    totals: dict[str, int]
    entriesWritten: list[str]  # noqa: N815
    build: BuildEntry | None
    errors: int
    siteSchemaVersion: int = 1  # noqa: N815 - entry shape written this run (1, 2 or 3)


NODE_ORDER = ("scout", "analyst", "judge", "writer", "fact_checker", "publisher")


def _label(repo: RepoSnapshot) -> str:
    return repo.full_name if repo.publishable else PRIVATE_LABEL


def build_run_log(
    *,
    repos: list[RepoSnapshot],
    decisions: dict[str, Decision],
    rejections: list[Rejection],
    written: dict[str, str],
    telemetry: Telemetry,
    started_at: datetime,
    finished_at: datetime,
    window_start: datetime,
    build: BuildEntry | None,
    errors: int,
    site_schema_version: int = 1,
) -> RunLog:
    by_name = {repo.full_name: repo for repo in repos}
    nodes = []
    for node in NODE_ORDER:
        stats = telemetry.nodes.get(node)
        nodes.append(
            NodeEntry(
                node=node,
                model=stats.model if stats else None,
                seconds=round(telemetry.node_seconds.get(node, 0.0), 1),
                modelSeconds=round(stats.seconds, 1) if stats else 0.0,
                calls=stats.calls if stats else 0,
                promptTokens=stats.prompt_tokens if stats else 0,
                completionTokens=stats.completion_tokens if stats else 0,
            )
        )
    decision_entries = []
    for name, decision in sorted(decisions.items()):
        repo = by_name[name]
        decision_entries.append(
            DecisionEntry(
                repo=_label(repo),
                tier=decision.tier,
                action=decision.action,
                total=decision.total,
                scores={
                    key: Score(
                        score=s.score,
                        max=2,
                        by=s.by,
                        reason=s.reason if repo.publishable else "",
                    )
                    for key, s in decision.scores.items()
                },
                reason=decision.reason,
                slug=written.get(name),
            )
        )
    return RunLog(
        schemaVersion=SCHEMA_VERSION,
        runDate=started_at.date().isoformat(),
        startedAt=started_at.isoformat(),
        finishedAt=finished_at.isoformat(),
        durationSeconds=round((finished_at - started_at).total_seconds(), 1),
        window={"from": window_start.isoformat(), "to": started_at.isoformat()},
        reposSeen=[
            RepoSeen(
                repo=_label(repo),
                private=repo.private,
                pushedAt=repo.pushed_at,
                commitsInWindow=repo.commits_in_window,
                excluded=repo.excluded_reason,
            )
            for repo in repos
        ],
        decisions=decision_entries,
        rejectedClaims=[
            RejectedClaim(
                repo=_label(by_name[r.repo]),
                stage=r.stage,
                item=r.item,
                text=r.text,
                reason=r.reason,
            )
            for r in rejections
        ],
        nodes=nodes,
        totals={
            "promptTokens": sum(n.promptTokens for n in nodes),
            "completionTokens": sum(n.completionTokens for n in nodes),
            "modelCalls": sum(n.calls for n in nodes),
        },
        entriesWritten=sorted(written.values()),
        build=build,
        errors=errors,
        siteSchemaVersion=site_schema_version,
    )
