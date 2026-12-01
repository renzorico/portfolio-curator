"""The pydantic port must agree with terminal-portfolio's zod schema.

Runs the real zod schema through Node on the same fixtures. Set
TERMINAL_PORTFOLIO_DIR to a checkout with node_modules installed
(defaults to ../terminal-portfolio next to this repo).
"""

from __future__ import annotations

import copy
import os
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from portfolio_curator import schema
from portfolio_curator.zod_bridge import validate_with_zod

CHECKOUT = Path(
    os.environ.get(
        "TERMINAL_PORTFOLIO_DIR",
        Path(__file__).resolve().parents[2] / "terminal-portfolio",
    )
)

pytestmark = [
    pytest.mark.node,
    pytest.mark.skipif(
        shutil.which("node") is None
        or not (CHECKOUT / "node_modules" / "zod").is_dir(),
        reason="needs node and a terminal-portfolio checkout with node_modules",
    ),
]

VALID = {
    "slug": "example-project",
    "title": "Example project",
    "tier": "standard",
    "category": "analysis",
    "order": 3,
    "summary": "A short summary.",
    "role": "I built it on my own.",
    "problem": "p",
    "data": "d",
    "approach": "a",
    "challenge": "c",
    "result": "r",
    "metrics": [{"label": "rows", "value": "1,000", "source": "README line 4"}],
    "drawing": {"pen": "teal", "motif": "diff"},
    "stack": ["python"],
    "links": {"repo": "https://github.com/renzorico/example"},
    "status": "maintained",
    "updatedAt": "2026-12-01",
    "source": "agent",
}


def _with(**changes: object) -> dict:
    entry = copy.deepcopy(VALID)
    for key, value in changes.items():
        if value is _DROP:
            entry.pop(key)
        else:
            entry[key] = value
    return entry


_DROP = object()

CASES: dict[str, dict] = {
    "valid": VALID,
    "valid_without_drawing": _with(drawing=_DROP),
    "valid_without_metrics": _with(metrics=_DROP),
    "valid_live_only": _with(links={"live": "https://example.com"}),
    "valid_scene": _with(drawing={"pen": "blue", "motif": "corpus", "scene": "trees"}),
    "valid_summary_120": _with(summary="x" * 120),
    "valid_approach_180": _with(approach="x" * 180),
    "valid_metric_extra_key_stripped": _with(
        metrics=[{"label": "a", "value": "1", "source": "s", "extra": 1}]
    ),
    "bad_slug_case": _with(slug="Example"),
    "bad_slug_underscore": _with(slug="example_project"),
    "bad_tier": _with(tier="skip"),
    "bad_category": _with(category="web"),
    "bad_order_negative": _with(order=-1),
    "bad_order_float": _with(order=1.5),
    "bad_summary_121": _with(summary="x" * 121),
    "bad_summary_emoji_over": _with(summary="\U0001f600" * 61),
    "bad_role_91": _with(role="x" * 91),
    "bad_problem_141": _with(problem="x" * 141),
    "bad_data_141": _with(data="x" * 141),
    "bad_approach_181": _with(approach="x" * 181),
    "bad_challenge_141": _with(challenge="x" * 141),
    "bad_result_161": _with(result="x" * 161),
    "bad_empty_problem": _with(problem=""),
    "bad_metric_no_source": _with(metrics=[{"label": "a", "value": "1"}]),
    "bad_metric_empty_source": _with(
        metrics=[{"label": "a", "value": "1", "source": ""}]
    ),
    "bad_pen": _with(drawing={"pen": "red", "motif": "diff"}),
    "bad_motif": _with(drawing={"pen": "teal", "motif": "spiral"}),
    "bad_drawing_extra": _with(
        drawing={"pen": "teal", "motif": "diff", "color": "#fff"}
    ),
    "bad_scene": _with(drawing={"pen": "teal", "motif": "diff", "scene": "Trees!"}),
    "bad_stack_empty": _with(stack=[]),
    "bad_stack_nine": _with(stack=[f"s{i}" for i in range(9)]),
    "bad_stack_blank_item": _with(stack=[""]),
    "bad_no_links": _with(links={}),
    "bad_link_not_url": _with(links={"repo": "not a url"}),
    "bad_status": _with(status="draft"),
    "bad_date": _with(updatedAt="1 Dec 2026"),
    "bad_source": _with(source="llm"),
    "bad_extra_key": _with(color="#fff"),
    "bad_missing_title": _with(title=_DROP),
}


def _pydantic_ok(entry: dict) -> bool:
    try:
        schema.Project.model_validate(entry)
    except ValidationError:
        return False
    return True


@pytest.fixture(scope="module")
def zod_report():
    return validate_with_zod(CHECKOUT, list(CASES.values()))


def test_enums_match(zod_report):
    enums = zod_report.enums
    assert tuple(enums["tiers"]) == schema.PROJECT_TIERS
    assert tuple(enums["categories"]) == schema.PROJECT_CATEGORIES
    assert tuple(enums["statuses"]) == schema.PROJECT_STATUSES
    assert tuple(enums["sources"]) == schema.ENTRY_SOURCES
    if zod_report.supports_drawing:
        assert tuple(enums["pens"]) == schema.DRAWING_PENS
        assert tuple(enums["motifs"]) == schema.DRAWING_MOTIFS


# Cases that only fail under the per-field caps agreed in Dec 2026. The site's
# zod schema may not enforce them yet; pydantic being stricter is safe.
CAP_CASES = frozenset(
    {
        "bad_summary_121",
        "bad_summary_emoji_over",
        "bad_role_91",
        "bad_problem_141",
        "bad_data_141",
        "bad_approach_181",
        "bad_challenge_141",
        "bad_result_161",
    }
)


def _zod_has_caps(zod_report) -> bool:
    return not zod_report.results[list(CASES).index("bad_role_91")].ok


@pytest.mark.parametrize("name", list(CASES))
def test_case_agrees(name, zod_report):
    index = list(CASES).index(name)
    zod_ok = zod_report.results[index].ok
    if not zod_report.supports_drawing and "drawing" in CASES[name]:
        pytest.skip("checkout's schema predates `drawing`")
    if name in CAP_CASES and not _zod_has_caps(zod_report):
        pytest.skip("checkout's schema predates the per-field length caps")
    assert _pydantic_ok(CASES[name]) == zod_ok, zod_report.results[index].issues


def test_case_names_match_expectations():
    for name, entry in CASES.items():
        assert _pydantic_ok(entry) == name.startswith("valid"), name
