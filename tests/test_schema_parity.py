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


V2_VALID = {
    key: value
    for key, value in VALID.items()
    if key not in ("problem", "data", "approach", "challenge", "result", "drawing")
} | {
    "story": [
        {"heading": "The line at 31 nights", "text": "Why the cap matters."},
        {"heading": "What it can't show", "text": "One plain caveat."},
    ],
    "headline": {"label": "listings", "value": "12,000", "source": "README line 4"},
    "drawing": {"pen": "teal"},
}


def _v2(**changes: object) -> dict:
    entry = copy.deepcopy(V2_VALID)
    for key, value in changes.items():
        if value is _DROP:
            entry.pop(key)
        else:
            entry[key] = value
    return entry


_STORY = V2_VALID["story"]

CASES_V2: dict[str, dict] = {
    "valid": V2_VALID,
    "valid_without_headline": _v2(headline=_DROP),
    "valid_without_drawing": _v2(drawing=_DROP),
    "valid_three_sections": _v2(story=[*_STORY, {"heading": "h", "text": "t"}]),
    "valid_heading_40_text_220": _v2(
        story=[{"heading": "h" * 40, "text": "t" * 220}, _STORY[1]]
    ),
    "valid_headline_extra_key_stripped": _v2(
        headline={"label": "a", "value": "1", "source": "s", "extra": 1}
    ),
    "bad_one_section": _v2(story=_STORY[:1]),
    "bad_four_sections": _v2(story=[*_STORY, *_STORY]),
    "bad_heading_41": _v2(story=[{"heading": "h" * 41, "text": "t"}, _STORY[1]]),
    "bad_text_221": _v2(story=[{"heading": "h", "text": "t" * 221}, _STORY[1]]),
    "bad_empty_heading": _v2(story=[{"heading": "", "text": "t"}, _STORY[1]]),
    "bad_story_extra_key": _v2(
        story=[{"heading": "h", "text": "t", "cites": ["c1"]}, _STORY[1]]
    ),
    "bad_headline_no_source": _v2(headline={"label": "a", "value": "1"}),
    "bad_motif_present": _v2(drawing={"pen": "teal", "motif": "diff"}),
    "bad_scene_present": _v2(drawing={"pen": "teal", "scene": "trees"}),
    "bad_old_problem_field": _v2(problem="p"),
    "bad_missing_story": _v2(story=_DROP),
    "bad_summary_121": _v2(summary="x" * 121),
    "bad_role_91": _v2(role="x" * 91),
    "valid_title_60": _v2(title="t" * 60),
    "valid_metric_at_caps": _v2(
        metrics=[{"label": "l" * 110, "value": "v" * 24, "source": "s" * 160}] * 4
    ),
    "valid_leap_day": _v2(updatedAt="2028-02-29"),
    "bad_title_61": _v2(title="t" * 61),
    "bad_reserved_slug": _v2(slug="notes"),
    "bad_date_feb_31": _v2(updatedAt="2026-02-31"),
    "bad_not_leap_day": _v2(updatedAt="2027-02-29"),
    "bad_http_repo_link": _v2(links={"repo": "http://github.com/renzorico/example"}),
    "bad_http_live_link": _v2(
        links={"live": "http://example.com", "repo": "https://github.com/renzorico/x"}
    ),
    "bad_five_metrics": _v2(metrics=[{"label": "l", "value": "1", "source": "s"}] * 5),
    "bad_metric_label_111": _v2(
        metrics=[{"label": "l" * 111, "value": "1", "source": "s"}]
    ),
    "bad_metric_value_25": _v2(metrics=[{"label": "l", "value": "v" * 25, "source": "s"}]),
    "bad_metric_source_161": _v2(
        metrics=[{"label": "l", "value": "1", "source": "s" * 161}]
    ),
    "bad_headline_value_25": _v2(headline={"label": "l", "value": "v" * 25, "source": "s"}),
}

_CROWD = {"kind": "crowd", "label": "matches", "shown": "74,848", "value": 74848}
_SHARE = {"kind": "share", "label": "right", "shown": "55%", "value": 55}
_BARS = [
    {"label": "Barcelona listings", "shown": "11,737", "value": 11737},
    {"label": "Madrid listings", "shown": "18,402", "value": 18402},
]
_LOOK = {"palette": "lemon", "teaser": "Why 31 nights?", "hook": "A map.", "figure": _CROWD}


def _look(**changes: object) -> dict:
    look = {k: v for k, v in (_LOOK | changes).items() if v is not _DROP}
    return _v2(look=look)


def _steps(*steps: str) -> dict:
    return _look(figure={"kind": "steps", "steps": list(steps)})


CASES_V3: dict[str, dict] = CASES_V2 | {
    "valid_look_crowd": _look(),
    "valid_look_share": _look(figure=_SHARE),
    "valid_look_share_decimal": _look(figure=_SHARE | {"value": 41.7}),
    "valid_look_compare": _look(figure={"kind": "compare", "items": _BARS}),
    "valid_look_steps": _steps("scrape", "clean", "draw"),
    "valid_look_no_figure": _look(figure=_DROP),
    "valid_look_texts_at_caps": _look(teaser="t" * 70, hook="h" * 170),
    "bad_look_palette": _look(palette="#ff0000"),
    "bad_look_teaser_71": _look(teaser="t" * 71),
    "bad_look_hook_171": _look(hook="h" * 171),
    "bad_look_no_hook": _look(hook=_DROP),
    "bad_look_extra_key": _look(ground="#ff0000"),
    "bad_look_kind": _look(figure=_CROWD | {"kind": "pie"}),
    "bad_look_value_zero": _look(figure=_CROWD | {"value": 0}),
    "bad_look_value_text": _look(figure=_CROWD | {"value": "74848"}),
    "valid_look_label_80": _look(figure=_CROWD | {"label": "l" * 80}),
    "bad_look_label_81": _look(figure=_CROWD | {"label": "l" * 81}),
    "bad_look_shown_25": _look(figure=_CROWD | {"shown": "1" * 25}),
    "bad_look_share_over_100": _look(figure=_SHARE | {"value": 101}),
    "bad_look_compare_one": _look(figure={"kind": "compare", "items": _BARS[:1]}),
    "bad_look_compare_six": _look(figure={"kind": "compare", "items": _BARS * 3}),
    "bad_look_two_steps": _steps("scrape", "draw"),
    "bad_look_step_25": _steps("scrape", "clean", "d" * 25),
    "bad_look_markup": _look(figure={"kind": "svg", "body": "<script>"}),
    "valid_slug_free": _v2(slug="more-trees"),
    "bad_slug_more": _v2(slug="more"),
    "bad_slug_top": _v2(slug="top"),
}

ALL_CASES = [
    (version, name)
    for version, cases in ((1, CASES), (2, CASES_V2), (3, CASES_V3))
    for name in cases
]


def _cases(version: int) -> dict[str, dict]:
    return {1: CASES, 2: CASES_V2, 3: CASES_V3}[version]


def _pydantic_ok(entry: dict, version: int = 1) -> bool:
    try:
        schema.project_model(version).model_validate(entry)
    except ValidationError:
        return False
    return True


@pytest.fixture(scope="module")
def zod_report():
    """The checkout's schema version decides which case set it is compared with."""
    version = validate_with_zod(CHECKOUT, []).schema_version
    return validate_with_zod(CHECKOUT, list(_cases(version).values()))


def test_enums_match(zod_report):
    enums = zod_report.enums
    assert tuple(enums["tiers"]) == schema.PROJECT_TIERS
    assert tuple(enums["categories"]) == schema.PROJECT_CATEGORIES
    assert tuple(enums["statuses"]) == schema.PROJECT_STATUSES
    assert tuple(enums["sources"]) == schema.ENTRY_SOURCES
    if zod_report.supports_drawing:
        assert tuple(enums["pens"]) == schema.DRAWING_PENS
    if zod_report.schema_version >= 3:
        assert tuple(enums["palettes"]) == schema.PALETTE_NAMES
    if enums.get("motifs") is not None:
        assert tuple(enums["motifs"]) == schema.DRAWING_MOTIFS


# Version 1 cases that only fail under the per-field caps agreed in Dec 2026. An
# older site schema may not enforce them; pydantic being stricter is safe.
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


@pytest.mark.parametrize(("version", "name"), ALL_CASES)
def test_case_agrees(version, name, zod_report):
    if zod_report.schema_version != version:
        pytest.skip(f"checkout's site schema is version {zod_report.schema_version}")
    cases = _cases(version)
    index = list(cases).index(name)
    zod_ok = zod_report.results[index].ok
    if version == 1:
        if not zod_report.supports_drawing and "drawing" in cases[name]:
            pytest.skip("checkout's schema predates `drawing`")
        if name in CAP_CASES and not _zod_has_caps(zod_report):
            pytest.skip("checkout's schema predates the per-field length caps")
    assert _pydantic_ok(cases[name], version) == zod_ok, zod_report.results[index].issues


@pytest.mark.parametrize("version", [1, 2])
def test_case_names_match_expectations(version):
    for name, entry in _cases(version).items():
        assert _pydantic_ok(entry, version) == name.startswith("valid"), name
