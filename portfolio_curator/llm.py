"""Structured calls to local Ollama models, with per-node timing and token accounting.

Every call sets `think: false` (langchain-ollama's `reasoning=False`) and
passes a JSON schema as `format`. Without both, qwen3 returned `{}` in a
previous project. Output is validated with pydantic and retried once with the
validation error appended.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from threading import Lock
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from portfolio_curator.config import OllamaConfig

SchemaT = TypeVar("SchemaT", bound=BaseModel)
MAX_ATTEMPTS = 2


class LLMOutputError(RuntimeError):
    pass


@dataclass
class NodeStats:
    model: str | None = None
    calls: int = 0
    failures: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class Telemetry:
    """Per-run counters. Node wall time is recorded separately from model time."""

    nodes: dict[str, NodeStats] = field(default_factory=lambda: defaultdict(NodeStats))
    node_seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    _lock: Lock = field(default_factory=Lock)

    def record_call(
        self, node: str, model: str, seconds: float, prompt: int, completion: int
    ) -> None:
        with self._lock:
            stats = self.nodes[node]
            stats.model = model
            stats.calls += 1
            stats.seconds += seconds
            stats.prompt_tokens += prompt
            stats.completion_tokens += completion

    def record_failure(self, node: str) -> None:
        with self._lock:
            self.nodes[node].failures += 1

    def record_node_time(self, node: str, seconds: float) -> None:
        with self._lock:
            self.node_seconds[node] += seconds


class LocalModels:
    def __init__(self, ollama: OllamaConfig, telemetry: Telemetry) -> None:
        self._ollama = ollama
        self.telemetry = telemetry

    def structured(
        self, *, node: str, model: str, system: str, user: str, schema: type[SchemaT]
    ) -> SchemaT:
        llm = ChatOllama(
            model=model,
            base_url=self._ollama.base_url,
            temperature=self._ollama.temperature,
            num_ctx=self._ollama.num_ctx,
            num_predict=self._ollama.num_predict,
            reasoning=False,
            format=schema.model_json_schema(),
            client_kwargs={"timeout": self._ollama.request_timeout_seconds},
        )
        # `format` constrains decoding but the model never sees field descriptions
        # (the Judge's rubric lives there), so the schema goes in the prompt too.
        schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        system = f"{system}\n\nReply with JSON only, matching this JSON schema:\n{schema_text}"
        messages = [SystemMessage(system), HumanMessage(user)]
        last_error = ""
        for _attempt in range(MAX_ATTEMPTS):
            started = time.perf_counter()
            response = llm.invoke(
                messages, config={"run_name": f"{node}:{model}", "tags": [node]}
            )
            usage = response.usage_metadata or {}
            self.telemetry.record_call(
                node,
                model,
                time.perf_counter() - started,
                usage.get("input_tokens", 0),
                usage.get("output_tokens", 0),
            )
            content = response.content if isinstance(response.content, str) else ""
            try:
                return schema.model_validate_json(content)
            except ValidationError as error:
                last_error = str(error)[:800]
                messages = [
                    *messages,
                    response,
                    HumanMessage(
                        "That JSON did not validate against the schema:\n"
                        f"{last_error}\nReturn corrected JSON only."
                    ),
                ]
        self.telemetry.record_failure(node)
        raise LLMOutputError(
            f"{node}: {model} returned invalid JSON twice: {last_error[:200]}"
        )
