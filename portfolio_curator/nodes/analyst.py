"""Analyst: extract cited facts from a README into the portfolio's vocabulary."""

from __future__ import annotations

import time
from typing import Literal

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from portfolio_curator.llm import LLMOutputError
from portfolio_curator.models import Claim, MetricClaim, RepoFacts, RepoSnapshot
from portfolio_curator.nodes.common import UNTRUSTED_NOTICE, log, metadata_block
from portfolio_curator.runtime import Runtime, get_runtime
from portfolio_curator.schema import ProjectCategory
from portfolio_curator.untrusted import prepare_readme

NODE = "analyst"
STACK_LIMIT = 8


class _ClaimOut(BaseModel):
    field: Literal["problem", "data", "approach", "challenge", "result"]
    text: str = Field(description="One short factual statement about the project.")
    quote: str = Field(
        description="Exact text copied from one README line, without the 'L12: ' prefix."
    )
    line: int = Field(description="The README line number the quote comes from.")


class _MetricOut(BaseModel):
    label: str = Field(
        description="What is counted or measured, e.g. 'ATP matches in training data'."
    )
    value: str = Field(
        description="The number exactly as written in the README, e.g. '74,848' or '55%'."
    )
    quote: str = Field(
        description="Exact text from one README line that contains the value."
    )
    line: int


class AnalystOutput(BaseModel):
    title: str = Field(description="Human-readable project name.")
    one_liner: str = Field(description="What the project is, in under 20 words.")
    category: ProjectCategory
    stack: list[str] = Field(
        description="Languages, libraries and tools named in the README or metadata."
    )
    claims: list[_ClaimOut] = Field(max_length=12)
    metrics: list[_MetricOut] = Field(max_length=6)


SYSTEM_PROMPT = f"""You extract facts about one software project for a data scientist's portfolio.
{UNTRUSTED_NOTICE}
Each README line is prefixed with its number, like "L12: ".

Rules:
- A claim is one short factual statement. Its `quote` is copied exactly from ONE README line
  (without the "L12: " prefix) and `line` is that line's number. If no line says it, leave it out.
- `field` says where the claim belongs: problem (why it exists), data (sources, size),
  approach (method, architecture), challenge (hard part solved),
  result (what it produces or achieved).
- GitHub metadata is context only: never turn it into a claim or metric (no commit counts,
  contributors, languages or dates from metadata).
- Metrics are only numbers written in the README: dataset sizes, accuracy, counts, users.
  Copy `value` exactly as written; the quote must contain it. Never compute, round or estimate.
- category is one of: ai-systems (LLM/agent systems), ml (trained models), analysis (data analysis,
  dashboards, maps), data-engineering (pipelines, scraping, ETL), product (user-facing apps).
- stack: lowercase names, most important first.
- Prefer fewer, well-quoted claims over many vague ones."""


def _user_prompt(repo: RepoSnapshot, numbered_readme: str, runtime: Runtime) -> str:
    limits = runtime.config.limits
    return (
        f"Metadata from GitHub (trusted): {metadata_block(repo, full=False)}\n\n"
        f"Return at most {limits.max_claims} claims and {limits.max_metrics} metrics.\n\n"
        f"<untrusted_readme>\n{numbered_readme}\n</untrusted_readme>"
    )


def analyse_repo(repo: RepoSnapshot, runtime: Runtime) -> RepoFacts:
    prepared = prepare_readme(repo.readme or "", runtime.config.limits.readme_max_chars)
    output = runtime.models.structured(
        node=NODE,
        model=runtime.config.models.analyst,
        system=SYSTEM_PROMPT,
        user=_user_prompt(repo, prepared.numbered, runtime),
        schema=AnalystOutput,
    )
    limits = runtime.config.limits
    return RepoFacts(
        repo=repo.full_name,
        title=output.title.strip() or repo.name,
        one_liner=output.one_liner.strip(),
        category=output.category,
        stack=[item.strip().lower() for item in output.stack if item.strip()][
            :STACK_LIMIT
        ],
        claims=[
            Claim(id=f"c{index}", **claim.model_dump())
            for index, claim in enumerate(output.claims[: limits.max_claims], start=1)
        ],
        metrics=[
            MetricClaim(id=f"m{index}", **metric.model_dump())
            for index, metric in enumerate(
                output.metrics[: limits.max_metrics], start=1
            )
        ],
        readme_truncated=prepared.truncated,
        injection_flags=prepared.injection_flags,
    )


def analyst(state: dict, config: RunnableConfig) -> dict:
    runtime = get_runtime(config)
    started = time.perf_counter()
    facts: dict[str, RepoFacts] = {}
    errors = list(state.get("errors", []))
    for repo in state["repos"]:
        if repo.excluded_reason or not repo.readme:
            continue
        log.info("analyst: %s", repo.name if repo.publishable else "private repo")
        try:
            facts[repo.full_name] = analyse_repo(repo, runtime)
        except LLMOutputError as error:
            errors.append({"repo": repo.full_name, "node": NODE, "error": str(error)})
    runtime.telemetry.record_node_time(NODE, time.perf_counter() - started)
    return {"facts": facts, "errors": errors}
