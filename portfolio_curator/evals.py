"""Evaluate the pipeline against Renzo's hand-labelled repos.

Labels live in evals/labels.csv (public repos only, so the file can be
committed). The pipeline runs in eval mode on exactly those repos, ignoring
the 7-day window and without publishing. Results go to
evals/results/<date>.json and evals/results/latest.json; the Publisher copies
latest.json into terminal-portfolio as content/evals/latest.json.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path

from portfolio_curator.config import PROJECT_ROOT
from portfolio_curator.models import Decision, FactCheck
from portfolio_curator.runtime import Runtime

LABELS_PATH = PROJECT_ROOT / "evals" / "labels.csv"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
TIERS = ("featured", "standard", "archive", "skip")
PUBLISHED_TIERS = frozenset({"featured", "standard", "archive"})
SCHEMA_VERSION = 1


def load_labels(path: Path = LABELS_PATH) -> dict[str, str]:
    """repo name -> expected tier, for rows Renzo has labelled."""
    labels = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            tier = (row.get("expected_tier") or "").strip().lower()
            if tier:
                if tier not in TIERS:
                    raise ValueError(
                        f"{row['repo']}: expected_tier must be one of {TIERS}"
                    )
                labels[row["repo"].strip()] = tier
    return labels


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def tier_metrics(pairs: list[tuple[str, str]]) -> dict:
    """pairs: (expected, predicted)."""
    per_tier = {}
    f1_scores = []
    for tier in TIERS:
        true_pos = sum(1 for e, p in pairs if e == tier and p == tier)
        predicted = sum(1 for _, p in pairs if p == tier)
        actual = sum(1 for e, _ in pairs if e == tier)
        precision = _ratio(true_pos, predicted)
        recall = _ratio(true_pos, actual)
        f1 = (
            round(2 * precision * recall / (precision + recall), 3)
            if precision and recall
            else (0.0 if actual else None)
        )
        if f1 is not None:
            f1_scores.append(f1)
        per_tier[tier] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": actual,
            "predicted": predicted,
        }
    rank = {tier: index for index, tier in enumerate(TIERS)}
    confusion = [
        [sum(1 for e, p in pairs if e == row and p == col) for col in TIERS]
        for row in TIERS
    ]
    publish_true_pos = sum(
        1 for e, p in pairs if e in PUBLISHED_TIERS and p in PUBLISHED_TIERS
    )
    return {
        "accuracy": _ratio(sum(1 for e, p in pairs if e == p), len(pairs)),
        "withinOneTier": _ratio(
            sum(1 for e, p in pairs if abs(rank[e] - rank[p]) <= 1), len(pairs)
        ),
        "macroF1": round(sum(f1_scores) / len(f1_scores), 3) if f1_scores else None,
        "perTier": per_tier,
        "confusion": {
            "labels": list(TIERS),
            "rowsAreExpected": True,
            "matrix": confusion,
        },
        "publishDecision": {
            "precision": _ratio(
                publish_true_pos, sum(1 for _, p in pairs if p in PUBLISHED_TIERS)
            ),
            "recall": _ratio(
                publish_true_pos, sum(1 for e, _ in pairs if e in PUBLISHED_TIERS)
            ),
        },
    }


def claim_metrics(final_state: dict) -> dict:
    facts = final_state.get("facts", {})
    checks: dict[str, FactCheck] = final_state.get("checks", {})
    analyst_items = sum(len(f.claims) + len(f.metrics) for f in facts.values())
    analyst_rejections = [
        r for c in checks.values() for r in c.rejections if r.stage == "analyst"
    ]
    first_pass = [r for r in final_state.get("draft_rejections", [])]
    drafts = final_state.get("drafts", {})
    fields_per_draft = 7  # title + six prose fields
    final_rejected = [
        r for c in checks.values() for r in c.rejections if r.stage == "writer"
    ]
    return {
        "analystItems": analyst_items,
        "analystRejected": len(analyst_rejections),
        "unsupportedClaimRate": _ratio(len(analyst_rejections), analyst_items),
        "rejectedByReason": dict(Counter(r.reason for r in analyst_rejections)),
        "drafts": len(drafts),
        "draftFields": len(drafts) * fields_per_draft,
        "draftFieldRejectionsAllPasses": len(first_pass),
        "draftFieldRejectionsFinal": len(final_rejected),
        "draftsPassingFactCheck": sum(1 for c in checks.values() if c.draft_ok),
    }


def build_results(
    labels: dict[str, str], final_state: dict, runtime: Runtime, seconds: float
) -> dict:
    decisions: dict[str, Decision] = final_state.get("decisions", {})
    rows = []
    for full_name, decision in sorted(decisions.items()):
        name = full_name.split("/")[-1]
        if name in labels:
            rows.append(
                {
                    "repo": full_name,
                    "expected": labels[name],
                    "predicted": decision.tier,
                    "total": decision.total,
                    "reason": decision.reason,
                }
            )
    missing = sorted(set(labels) - {row["repo"].split("/")[-1] for row in rows})
    pairs = [(row["expected"], row["predicted"]) for row in rows]
    telemetry = runtime.telemetry
    evaluated = sum(1 for r in final_state.get("repos", []) if not r.excluded_reason)
    return {
        "schemaVersion": SCHEMA_VERSION,
        "evaluatedAt": runtime.started_at.isoformat(),
        "labelSet": {
            "file": "evals/labels.csv",
            "labelled": len(labels),
            "scored": len(rows),
            "missing": missing,
            "labelledBy": "Renzo, by hand",
        },
        "models": runtime.config.models.model_dump(),
        "tiers": tier_metrics(pairs),
        "claims": claim_metrics(final_state),
        "timing": {
            "totalSeconds": round(seconds, 1),
            "reposRun": evaluated,
            "secondsPerRepo": round(seconds / evaluated, 1) if evaluated else None,
            "nodes": {
                node: {
                    "seconds": round(telemetry.node_seconds.get(node, 0.0), 1),
                    "calls": stats.calls,
                    "promptTokens": stats.prompt_tokens,
                    "completionTokens": stats.completion_tokens,
                }
                for node, stats in telemetry.nodes.items()
            },
        },
        "rows": rows,
    }


def write_results(results: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    dated = RESULTS_DIR / f"{results['evaluatedAt'][:10]}.json"
    dated.write_text(text)
    (RESULTS_DIR / "latest.json").write_text(text)
    return dated


def timed(fn, *args, **kwargs) -> tuple[object, float]:
    started = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - started
