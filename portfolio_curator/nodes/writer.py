"""Writer: turn verified facts into a terminal-portfolio entry.

The entry shape follows the site's schema version on the base branch
(`runtime.schema_version`, read at the start of each run): version 1 has five
fixed prose fields and a pen + motif drawing; version 2 has 2-3 `story`
sections with project-specific headings, an optional `headline` metric and a
pen only; version 3 adds `look`, which the Designer (designer.py) makes. The model
writes prose and picks enums. Everything else is set in code from GitHub
metadata or rules: slug, links, status, role, order, dates, metric sources.
Every prose field must cite claim ids, which the Fact-checker verifies.
"""

from __future__ import annotations

import json
import time

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field, ValidationError

from portfolio_curator import rules
from portfolio_curator.llm import LLMOutputError
from portfolio_curator.models import (
    Decision,
    Draft,
    FactCheck,
    FieldDraft,
    RepoFacts,
    RepoSnapshot,
)
from portfolio_curator.nodes.common import log
from portfolio_curator.nodes.designer import try_design
from portfolio_curator.nodes.shorten import shorten
from portfolio_curator.runtime import Runtime, get_runtime
from portfolio_curator.schema import (
    FIELD_MAX_LENGTHS,
    METRIC_MAX_LENGTHS,
    STACK_MAX_ITEMS,
    STORY_HEADING_MAX_LENGTH,
    STORY_MAX_ITEMS,
    STORY_MIN_ITEMS,
    STORY_TEXT_MAX_LENGTH,
    SUMMARY_MAX_LENGTH,
    TITLE_MAX_LENGTH,
    V2_FIELD_MAX_LENGTHS,
    DrawingMotif,
    DrawingPen,
    ProjectCategory,
    js_length,
    metric_fits,
)
from portfolio_curator.untrusted import prepare_readme, quote_found

NODE = "writer"
PROSE_FIELDS = ("summary", "problem", "data", "approach", "challenge", "result")
MAX_METRICS_SHOWN = 4  # the site's cap (schema.METRICS_MAX_ITEMS)
SHORT_SHA_LENGTH = 12


class _Field(BaseModel):
    text: str
    cites: list[str] = Field(
        description="Ids of the claims/metrics this text relies on, e.g. ['c2','m1']."
    )


class _WriterBase(BaseModel):
    title: str = Field(
        description=f"Human-readable project name, not the repo slug; at most "
        f"{TITLE_MAX_LENGTH} characters."
    )
    summary: _Field = Field(
        description=f"One sentence, at most {FIELD_MAX_LENGTHS['summary']} characters."
    )


class WriterOutput(_WriterBase):
    """Schema version 1."""

    problem: _Field = Field(
        description=f"At most {FIELD_MAX_LENGTHS['problem']} characters."
    )
    data: _Field = Field(description=f"At most {FIELD_MAX_LENGTHS['data']} characters.")
    approach: _Field = Field(
        description=f"At most {FIELD_MAX_LENGTHS['approach']} characters."
    )
    challenge: _Field = Field(
        description=f"At most {FIELD_MAX_LENGTHS['challenge']} characters."
    )
    result: _Field = Field(
        description=f"At most {FIELD_MAX_LENGTHS['result']} characters."
    )
    metric_ids: list[str] = Field(description="Up to 4 metric ids worth showing.")
    category: ProjectCategory
    stack: list[str]
    pen: DrawingPen
    motif: DrawingMotif = Field(
        description="distribution: histograms/stats; commit-graph: pipelines/versioning; "
        "dot-map: maps/geo; diff: text or law changes; block-plan: cities/buildings; "
        "corpus: text/NLP/ML corpora; ballot: elections/voting; timeline: time series/events; "
        "buffer: radius/proximity analysis."
    )


class _Section(BaseModel):
    heading: str = Field(
        description=f"At most {STORY_HEADING_MAX_LENGTH} characters, specific to this "
        "project, e.g. 'The line at 31 nights' or 'What it can't show'."
    )
    text: str = Field(description=f"At most {STORY_TEXT_MAX_LENGTH} characters.")
    cites: list[str] = Field(
        description="Ids of the claims/metrics this section relies on."
    )


class WriterOutputV2(_WriterBase):
    """Schema version 2."""

    story: list[_Section] = Field(
        min_length=STORY_MIN_ITEMS,
        max_length=STORY_MAX_ITEMS,
        description=f"{STORY_MIN_ITEMS} or {STORY_MAX_ITEMS} sections.",
    )
    headline_id: str | None = Field(
        description="Id of the one metric that carries the project, or null."
    )
    metric_ids: list[str] = Field(
        description="Up to 4 other metric ids worth showing; not the headline."
    )
    category: ProjectCategory
    stack: list[str]
    pen: DrawingPen


_RULES = """Always write in English, also when the facts are in Spanish.
Use ONLY the facts provided. Never add a number, date, name, tool or outcome that is not
in a fact; if a part has little support, write less rather than guessing.
Voice: short, plain, specific English, in the author's first person where natural ("I scraped",
"I built"). No marketing words (revolutionary, cutting-edge, seamless, powerful, leverage,
robust). State a caveat or limitation in one plain line, without apologising.
Never pick a metric that counts tests, golden cases or validation checks; prefer outcomes.
Length limits are hard and you cannot count exactly: aim for about 80% of each limit."""

_CAPS = ", ".join(
    f"{field} {cap}" for field, cap in FIELD_MAX_LENGTHS.items() if field != "role"
)

SYSTEM_PROMPT = f"""You write portfolio entries for a data scientist, for recruiters to read.
{_RULES}
Every field, including challenge, cites at least one fact id it relies on; for challenge, cite
the approach or data fact that shows the hard part.
Hard length limits in characters: {_CAPS}. Count them; shorter is better.
problem: why it exists. data: sources and size. approach: method. challenge: hardest part.
result: what it produces or achieved. stack: max {STACK_MAX_ITEMS} lowercase items."""

_EXAMPLES = " and ".join(f'"{h}"' for h in rules.EXAMPLE_HEADINGS)

SYSTEM_PROMPT_V2 = f"""You write one-screen portfolio entries for a data scientist, for recruiters.
{_RULES}
summary: one sentence, at most {V2_FIELD_MAX_LENGTHS['summary']} characters.
story: {STORY_MIN_ITEMS} or {STORY_MAX_ITEMS} sections that tell this project's own story, in the
order that suits it: why it exists, the part that makes it interesting, what it found or cannot
show. Each heading (at most {STORY_HEADING_MAX_LENGTH} characters) names this project's own
subject: its place, data, number or finding. For style only, another project used
{_EXAMPLES}; never reuse those, and never a generic label such as Problem, Data, Approach,
Challenge, Result, Overview, Why it exists or How it works. Add a caveat section only when a fact
states a real limitation, and name it in this project's terms (what data, place or period it
cannot speak for). Each text is 1-2 short sentences, at most {STORY_TEXT_MAX_LENGTH} characters,
and cites the fact ids it relies on.
headline_id: the one verified metric that carries the project (an outcome a reader cares about),
or null when no metric does. stack: max {STACK_MAX_ITEMS} lowercase items."""


def _verified_facts(
    facts: RepoFacts, check: FactCheck | None, schema_version: int
) -> tuple[list, list]:
    if check is None:
        return facts.claims, _showable(facts.metrics, schema_version)
    claims = [c for c in facts.claims if c.id in check.verified_claim_ids]
    metrics = [m for m in facts.metrics if m.id in check.verified_metric_ids]
    return claims, _showable(metrics, schema_version)


def _showable(metrics: list, schema_version: int) -> list:
    """Metrics the Writer may use: no test counts, and within the site's caps.

    The Analyst wrote these labels and values from the README, so the Writer can't
    shorten them; one that doesn't fit is left out rather than failing the entry.
    """
    return [
        m
        for m in metrics
        if not rules.is_test_count_metric(m.label, m.value)
        and (schema_version == 1 or metric_fits(m.label, m.value))
    ]


def _user_prompt(
    repo: RepoSnapshot,
    facts: RepoFacts,
    claims,
    metrics,
    feedback: list[str],
    previous: Draft | None = None,
) -> str:
    payload = {
        "repo": repo.name,
        "title_hint": facts.title,
        "one_liner": facts.one_liner,
        "category_hint": facts.category,
        "stack_hint": facts.stack,
        "claims": [
            {"id": c.id, "field": c.field, "text": c.text, "quote": c.quote}
            for c in claims
        ],
        "metrics": [{"id": m.id, "label": m.label, "value": m.value} for m in metrics],
    }
    text = f"Facts: {json.dumps(payload, ensure_ascii=False)}"
    if feedback:
        if previous is not None:
            # Revise, don't rewrite: a fresh draft tends to break rules the first one kept.
            shown = {
                field: {"text": item.text, "cites": item.cites}
                for field, item in previous.fields.items()
            }
            text += (
                "\n\nYour previous draft, field by field. Keep every part the problems "
                "below do not name exactly as it is:\n"
                f"{json.dumps(shown, ensure_ascii=False)}"
            )
        text += "\n\nA fact-checker rejected that draft. Fix these problems:\n- "
        text += "\n- ".join(feedback)
    return text


def _metric_source(repo: RepoSnapshot, line: int) -> str:
    """Permalink to the README line at the scanned commit.

    The site caps `source` (160 characters in schema version 2); a long repo name
    falls back to an abbreviated commit id, which GitHub resolves the same way.
    """
    path = repo.readme_path or "README.md"
    if repo.private:
        return f"{path} line {line}"
    ref = repo.head_sha or "HEAD"
    link = f"{repo.url}/blob/{ref}/{path}#L{line}"
    if js_length(link) > METRIC_MAX_LENGTHS["source"] and repo.head_sha:
        link = f"{repo.url}/blob/{repo.head_sha[:SHORT_SHA_LENGTH]}/{path}#L{line}"
    return link


def _status(repo: RepoSnapshot) -> str:
    if repo.archived:
        return "archived"
    return (
        "live"
        if rules.live_link(repo)
        else "maintained"
    )


def _role(repo: RepoSnapshot) -> str:
    """Set in code from contributor counts, in the site's first-person voice."""
    if repo.contributors <= 1:
        return "I built it on my own."
    return f"I built it with {repo.contributors - 1} other contributor(s)."


def _order(repo: RepoSnapshot, tier: str, runtime: Runtime) -> int:
    existing = repo.existing_entry
    if existing and existing.get("tier") == tier:
        return int(existing["order"])
    orders = [
        int(e["order"]) for e in runtime.existing_entries if e.get("tier") == tier
    ]
    return max(orders, default=-1) + 1


def _metric_json(repo: RepoSnapshot, lines: list[str], metric) -> dict:
    return {
        "label": metric.label,
        "value": metric.value,
        "source": _metric_source(
            repo, quote_found(lines, metric.quote, metric.line) or metric.line
        ),
    }


def _clean(text: str) -> str:
    return " ".join(text.split())


def build_entry(
    repo: RepoSnapshot,
    decision: Decision,
    output: WriterOutput | WriterOutputV2,
    metrics,
    runtime: Runtime,
) -> dict:
    lines = prepare_readme(
        repo.readme or "", runtime.config.limits.readme_max_chars
    ).lines
    by_id = {m.id: m for m in metrics}
    headline = by_id.get(getattr(output, "headline_id", None) or "")
    chosen = [
        by_id[i]
        for i in output.metric_ids
        if i in by_id and by_id[i] is not headline
    ][:MAX_METRICS_SHOWN]
    entry = {
        "slug": (repo.existing_entry or {}).get("slug") or rules.slug_for(repo.name),
        "title": _clean(output.title) or repo.name,
        "tier": decision.tier,
        "category": output.category,
        "order": _order(repo, decision.tier, runtime),
        "summary": _clean(output.summary.text),
        "role": _role(repo),
    }
    if isinstance(output, WriterOutputV2):
        entry["story"] = [
            {"heading": _clean(item.heading), "text": _clean(item.text)}
            for item in output.story
        ]
        if headline is not None:
            entry["headline"] = _metric_json(repo, lines, headline)
        drawing = {"pen": output.pen}
    else:
        entry |= {name: _clean(getattr(output, name).text) for name in PROSE_FIELDS[1:]}
        drawing = {"pen": output.pen, "motif": output.motif}
    entry |= {
        "metrics": [_metric_json(repo, lines, m) for m in chosen],
        "drawing": drawing,
        "stack": [s.strip().lower() for s in output.stack if s.strip()][
            :STACK_MAX_ITEMS
        ]
        or [next(iter(repo.languages), "python").lower()],
        "links": rules.links_for(repo),
        "status": _status(repo),
        "updatedAt": runtime.run_date,
        "source": "agent",
    }
    # Not validated here: the Fact-checker validates it against the site schema and
    # turns any failure (a text over its cap, say) into feedback for one revision.
    return entry


def _draft_fields(entry: dict, output: WriterOutput | WriterOutputV2) -> dict:
    """Each text the fact-checker must verify, keyed by where it sits in the entry."""
    fields = {
        "title": FieldDraft(text=entry["title"], cites=[]),
        "summary": FieldDraft(text=entry["summary"], cites=output.summary.cites),
    }
    if isinstance(output, WriterOutputV2):
        for number, (item, raw) in enumerate(
            zip(entry["story"], output.story, strict=True), start=1
        ):
            fields[f"story.{number}.heading"] = FieldDraft(text=item["heading"], cites=[])
            fields[f"story.{number}.text"] = FieldDraft(text=item["text"], cites=raw.cites)
    else:
        for name in PROSE_FIELDS[1:]:
            fields[name] = FieldDraft(text=entry[name], cites=getattr(output, name).cites)
    return fields


def write_repo(
    repo: RepoSnapshot,
    facts: RepoFacts,
    decision: Decision,
    check: FactCheck | None,
    revision: int,
    runtime: Runtime,
    previous: Draft | None = None,
    looks: list[dict] | None = None,
) -> Draft:
    """`looks`: how the other projects are dressed, on the site and in this run."""
    claims, metrics = _verified_facts(facts, check, runtime.schema_version)
    version_two = runtime.schema_version >= 2
    output = runtime.models.structured(
        node=NODE,
        model=runtime.config.models.writer,
        system=SYSTEM_PROMPT_V2 if version_two else SYSTEM_PROMPT,
        user=_user_prompt(
            repo, facts, claims, metrics, check.feedback if check else [], previous
        ),
        schema=WriterOutputV2 if version_two else WriterOutput,
    )
    summary = _clean(output.summary.text)
    if js_length(summary) > SUMMARY_MAX_LENGTH:
        output.summary.text = shorten(
            summary, SUMMARY_MAX_LENGTH, runtime.config.models.writer, runtime
        )
    entry = build_entry(repo, decision, output, metrics, runtime)
    # Metric ids the draft shows, headline included; ids the model made up are ignored,
    # as build_entry ignores them.
    known = {m.id for m in metrics}
    used = [i for i in [*output.metric_ids, getattr(output, "headline_id", None)] if i in known]
    fields = _draft_fields(entry, output)
    if runtime.schema_version >= 3:
        designed = try_design(
            repo, entry, claims, metrics, looks or [], runtime, getattr(output, "headline_id", None)
        )
        if designed is not None:
            entry["look"], look_fields, look_metrics = designed
            fields |= look_fields
            used += look_metrics
    return Draft(
        repo=repo.full_name,
        revision=revision,
        entry=entry,
        fields=fields,
        metric_ids=list(dict.fromkeys(used)),
    )


def needs_writing(decision: Decision, eval_mode: bool) -> bool:
    if decision.tier == "skip":
        return False
    # In eval mode, write every non-skip repo so claim support is measured on more drafts.
    return eval_mode or decision.action in ("create", "update")


def writer(state: dict, config: RunnableConfig) -> dict:
    runtime = get_runtime(config)
    started = time.perf_counter()
    revision = state.get("revision", 0)
    checks: dict[str, FactCheck] = state.get("checks", {})
    drafts: dict[str, Draft] = dict(state.get("drafts", {}))
    errors = list(state.get("errors", []))
    repos = {repo.full_name: repo for repo in state["repos"]}
    eval_mode = runtime.explicit_repos is not None

    for name, decision in state["decisions"].items():
        if not needs_writing(decision, eval_mode) or name not in state["facts"]:
            continue
        if revision > 0 and checks.get(name) and checks[name].draft_ok:
            continue  # only revise drafts the fact-checker rejected
        log.info("writer: %s (revision %d)", repos[name].name, revision)
        slug = (repos[name].existing_entry or {}).get("slug")
        others = [e for e in runtime.existing_entries if e.get("slug") != slug]
        others += [draft.entry for other, draft in drafts.items() if other != name]
        try:
            drafts[name] = write_repo(
                repos[name],
                state["facts"][name],
                decision,
                checks.get(name),
                revision,
                runtime,
                previous=drafts.get(name) if revision > 0 else None,
                looks=[entry["look"] for entry in others if entry.get("look")],
            )
        except (LLMOutputError, ValidationError) as error:
            errors.append({"repo": name, "node": NODE, "error": str(error)[:300]})
            drafts.pop(name, None)
    runtime.telemetry.record_node_time(NODE, time.perf_counter() - started)
    return {"drafts": drafts, "errors": errors}
