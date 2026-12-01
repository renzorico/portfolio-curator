"""Writer: turn verified facts into a terminal-portfolio entry.

The model writes prose and picks enums (category, pen, motif). Everything
else is set in code from GitHub metadata or rules: slug, links, status,
role, order, dates, metric sources. Every prose field must cite claim ids,
which the Fact-checker verifies.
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
from portfolio_curator.runtime import Runtime, get_runtime
from portfolio_curator.schema import (
    FIELD_MAX_LENGTHS,
    STACK_MAX_ITEMS,
    DrawingMotif,
    DrawingPen,
    Project,
    ProjectCategory,
)
from portfolio_curator.untrusted import prepare_readme, quote_found

NODE = "writer"
PROSE_FIELDS = ("summary", "problem", "data", "approach", "challenge", "result")
MAX_METRICS_SHOWN = 4


class _Field(BaseModel):
    text: str
    cites: list[str] = Field(
        description="Ids of the claims/metrics this text relies on, e.g. ['c2','m1']."
    )


class WriterOutput(BaseModel):
    title: str = Field(description="Human-readable project name, not the repo slug.")
    summary: _Field = Field(
        description=f"One sentence, at most {FIELD_MAX_LENGTHS['summary']} characters."
    )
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


_CAPS = ", ".join(
    f"{field} {cap}" for field, cap in FIELD_MAX_LENGTHS.items() if field != "role"
)

SYSTEM_PROMPT = f"""You write portfolio entries for a data scientist, for recruiters to read.
Use ONLY the facts provided. Every field, including challenge, cites at least one fact id it
relies on; for challenge, cite the approach or data fact that shows the hard part. Never add a
number, date, name, tool or outcome that is not in a fact; if a field has little support, write
less rather than guessing.
Voice: short, plain, specific English, in the author's first person where natural ("I scraped",
"I built"). No marketing words (revolutionary, cutting-edge, seamless, powerful, leverage,
robust). State a caveat or limitation in one plain line, without apologising.
Hard length limits in characters: {_CAPS}. Count them; shorter is better.
problem: why it exists. data: sources and size. approach: method. challenge: hardest part.
result: what it produces or achieved. stack: max {STACK_MAX_ITEMS} lowercase items."""


def _verified_facts(facts: RepoFacts, check: FactCheck | None) -> tuple[list, list]:
    if check is None:
        return facts.claims, facts.metrics
    claims = [c for c in facts.claims if c.id in check.verified_claim_ids]
    metrics = [m for m in facts.metrics if m.id in check.verified_metric_ids]
    return claims, metrics


def _user_prompt(
    repo: RepoSnapshot, facts: RepoFacts, claims, metrics, feedback: list[str]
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
        text += (
            "\n\nA fact-checker rejected your previous draft. Fix these problems:\n- "
        )
        text += "\n- ".join(feedback)
    return text


def _metric_source(repo: RepoSnapshot, line: int) -> str:
    path = repo.readme_path or "README.md"
    ref = repo.head_sha or "HEAD"
    return f"{repo.url}/blob/{ref}/{path}#L{line}"


def _status(repo: RepoSnapshot) -> str:
    if repo.archived:
        return "archived"
    return (
        "live"
        if repo.homepage and repo.homepage.startswith("https://")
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


def build_entry(
    repo: RepoSnapshot,
    decision: Decision,
    output: WriterOutput,
    metrics,
    runtime: Runtime,
) -> dict:
    lines = prepare_readme(
        repo.readme or "", runtime.config.limits.readme_max_chars
    ).lines
    chosen = [m for m in metrics if m.id in output.metric_ids][:MAX_METRICS_SHOWN]
    links = {"repo": repo.url}
    if repo.homepage and repo.homepage.startswith("https://"):
        links = {"live": repo.homepage, "repo": repo.url}
    entry = {
        "slug": (repo.existing_entry or {}).get("slug") or rules.slug_for(repo.name),
        "title": " ".join(output.title.split()) or repo.name,
        "tier": decision.tier,
        "category": output.category,
        "order": _order(repo, decision.tier, runtime),
        "summary": " ".join(output.summary.text.split()),
        "role": _role(repo),
        **{
            name: " ".join(getattr(output, name).text.split())
            for name in PROSE_FIELDS[1:]
        },
        "metrics": [
            {
                "label": m.label,
                "value": m.value,
                "source": _metric_source(
                    repo, quote_found(lines, m.quote, m.line) or m.line
                ),
            }
            for m in chosen
        ],
        "drawing": {"pen": output.pen, "motif": output.motif},
        "stack": [s.strip().lower() for s in output.stack if s.strip()][
            :STACK_MAX_ITEMS
        ]
        or [next(iter(repo.languages), "python").lower()],
        "links": links,
        "status": _status(repo),
        "updatedAt": runtime.run_date,
        "source": "agent",
    }
    return Project.model_validate(entry).to_json_dict()


def write_repo(
    repo: RepoSnapshot,
    facts: RepoFacts,
    decision: Decision,
    check: FactCheck | None,
    revision: int,
    runtime: Runtime,
) -> Draft:
    claims, metrics = _verified_facts(facts, check)
    output = runtime.models.structured(
        node=NODE,
        model=runtime.config.models.writer,
        system=SYSTEM_PROMPT,
        user=_user_prompt(
            repo, facts, claims, metrics, check.feedback if check else []
        ),
        schema=WriterOutput,
    )
    entry = build_entry(repo, decision, output, metrics, runtime)
    fields = {
        name: FieldDraft(text=entry[name], cites=getattr(output, name).cites)
        for name in PROSE_FIELDS
    }
    fields["title"] = FieldDraft(text=entry["title"], cites=[])
    return Draft(
        repo=repo.full_name,
        revision=revision,
        entry=entry,
        fields=fields,
        metric_ids=[m for m in output.metric_ids if m in {x.id for x in metrics}],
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
        try:
            drafts[name] = write_repo(
                repos[name],
                state["facts"][name],
                decision,
                checks.get(name),
                revision,
                runtime,
            )
        except (LLMOutputError, ValidationError) as error:
            errors.append({"repo": name, "node": NODE, "error": str(error)[:300]})
            drafts.pop(name, None)
    runtime.telemetry.record_node_time(NODE, time.perf_counter() - started)
    return {"drafts": drafts, "errors": errors}
