"""Optional local tracing to Arize Phoenix (OpenTelemetry + OpenInference).

Spans cover every LangGraph node and every model call, with prompts,
outputs, token counts and latency. Phoenix runs on 127.0.0.1 and stores
traces locally; if it is not running, the pipeline runs without tracing.
"""

from __future__ import annotations

import logging
import urllib.request
from urllib.parse import urlparse

from portfolio_curator.config import LOOPBACK_HOSTS, TracingConfig

log = logging.getLogger("portfolio_curator")
PROBE_TIMEOUT_SECONDS = 2


def _phoenix_up(endpoint: str) -> bool:
    parsed = urlparse(endpoint)
    root = f"{parsed.scheme}://{parsed.netloc}/"
    try:
        with urllib.request.urlopen(
            root, timeout=PROBE_TIMEOUT_SECONDS
        ):  # noqa: S310 - loopback only
            return True
    except OSError:
        return False


def setup_tracing(config: TracingConfig) -> bool:
    if not config.enabled:
        return False
    if urlparse(config.collector_endpoint).hostname not in LOOPBACK_HOSTS:
        raise ValueError("tracing endpoint must be local; traces contain README text")
    if not _phoenix_up(config.collector_endpoint):
        log.warning(
            "Phoenix not reachable at %s; running without tracing",
            config.collector_endpoint,
        )
        return False
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from phoenix.otel import register

    provider = register(
        project_name=config.project,
        endpoint=config.collector_endpoint,
        batch=True,
        set_global_tracer_provider=False,
        verbose=False,
    )
    LangChainInstrumentor().instrument(tracer_provider=provider)
    log.info("tracing to Phoenix project %r", config.project)
    return True
