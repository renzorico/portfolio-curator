"""The LangGraph pipeline.

    scout -> analyst -> judge -> writer -> fact_checker -+-> publisher -> END
                                   ^                     |
                                   +---- revise ---------+   (rejected drafts, max N times)

Each stage processes every repo before the next stage starts. On one local
GPU this keeps each model loaded for a whole stage instead of swapping
models per repo.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from portfolio_curator.models import (
    Decision,
    Draft,
    FactCheck,
    Rejection,
    RepoFacts,
    RepoSnapshot,
)
from portfolio_curator.nodes.analyst import analyst
from portfolio_curator.nodes.fact_checker import fact_checker, verify_facts
from portfolio_curator.nodes.judge import judge
from portfolio_curator.nodes.publisher import publisher
from portfolio_curator.nodes.scout import scout
from portfolio_curator.nodes.writer import needs_writing, writer
from portfolio_curator.runtime import get_runtime


class CuratorState(TypedDict, total=False):
    repos: list[RepoSnapshot]
    facts: dict[str, RepoFacts]
    decisions: dict[str, Decision]
    drafts: dict[str, Draft]
    checks: dict[str, FactCheck]
    revision: int
    draft_rejections: list[Rejection]
    errors: list[dict[str, Any]]
    publish: dict[str, Any]


def route_after_fact_check(state: CuratorState, config: RunnableConfig) -> str:
    runtime = get_runtime(config)
    eval_mode = runtime.explicit_repos is not None
    checks = state.get("checks", {})
    pending = [
        name
        for name, decision in state["decisions"].items()
        if needs_writing(decision, eval_mode)
        and name in state.get("facts", {})
        and name in checks
        and not checks[name].draft_ok
    ]
    if (
        pending
        and state.get("revision", 0) <= runtime.config.limits.max_writer_revisions
    ):
        return "writer"
    return "publisher" if not eval_mode else END


def build_graph():
    graph = StateGraph(CuratorState)
    graph.add_node("scout", scout)
    graph.add_node("analyst", analyst)
    graph.add_node("judge", judge)
    graph.add_node("verify_facts", verify_facts)
    graph.add_node("writer", writer)
    graph.add_node("fact_checker", fact_checker)
    graph.add_node("publisher", publisher)
    graph.add_edge(START, "scout")
    graph.add_edge("scout", "analyst")
    graph.add_edge("analyst", "judge")
    graph.add_edge("judge", "verify_facts")
    graph.add_edge("verify_facts", "writer")
    graph.add_edge("writer", "fact_checker")
    graph.add_conditional_edges(
        "fact_checker", route_after_fact_check, ["writer", "publisher", END]
    )
    graph.add_edge("publisher", END)
    return graph.compile()
