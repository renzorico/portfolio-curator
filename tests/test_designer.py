"""The Designer: what a model may decide about a page, and what code decides or checks."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from portfolio_curator import rules
from portfolio_curator.config import load_config
from portfolio_curator.llm import LLMOutputError, Telemetry
from portfolio_curator.models import Claim, MetricClaim, RepoSnapshot
from portfolio_curator.nodes.designer import (
    PALETTE_MOODS,
    DesignerOutput,
    _whole_sentences,
    build_figure,
    free_palettes,
    parse_quantity,
    text_problems,
    try_design,
)
from portfolio_curator.runtime import Runtime
from portfolio_curator.schema import PALETTE_NAMES, Look


def _claim(number: int, quote: str) -> Claim:
    return Claim(id=f"c{number}", field="approach", text=quote, quote=quote, line=number)


def _metric(number: int, label: str, value: str) -> MetricClaim:
    return MetricClaim(
        id=f"m{number}", label=label, value=value, quote=f"{value} {label}", line=number
    )


CLAIMS = [
    _claim(1, "Scrapes every listing from the public site each night"),
    _claim(2, "Cleans the addresses and removes duplicates"),
    _claim(3, "Draws a map of prices by neighbourhood"),
]
LISTINGS = [
    _metric(1, "Barcelona listings", "11,737"),
    _metric(2, "Madrid listings", "18,402"),
    _metric(3, "of prices guessed right", "55%"),
]
STEPS = [
    {"label": "scrape every listing", "cites": ["c1"]},
    {"label": "clean the addresses", "cites": ["c2"]},
    {"label": "draw a map", "cites": ["c3"]},
]
REPO = RepoSnapshot(
    full_name="renzorico/x",
    name="x",
    url="https://github.com/renzorico/x",
    private=False,
    publishable=True,
    fork=False,
    archived=False,
    pushed_at="2026-12-20T10:00:00Z",
)


def _output(**changes: object) -> DesignerOutput:
    base = {
        "palette": "lemon",
        "teaser": {"text": "What does a flat cost, street by street?", "cites": ["c3"]},
        "hook": {"text": "A map of prices from 11,737 Barcelona listings.", "cites": ["m1"]},
        "drawing": "steps",
        "metric_id": None,
        "compare_ids": [],
        "steps": STEPS,
    }
    return DesignerOutput.model_validate(base | changes)


@pytest.mark.parametrize(
    ("shown", "expected"),
    [
        ("74,848", (74848, False)),
        ("8,000+", (8000, False)),
        ("2.4M", (2_400_000, False)),
        ("55%", (55, True)),
        ("41.7%", (41.7, True)),
        ("140%", None),
        ("0", None),
        ("74.848", None),  # Spanish thousands or a decimal: can't tell
        ("ρ 0.76", None),
        ("2021-2026", None),
        ("55% (53 resolved)", None),
    ],
)
def test_only_plain_quantities_are_drawn(shown, expected):
    assert parse_quantity(shown) == expected


@pytest.mark.parametrize("label", ["Minimum residents per cell", "median rent", "seconds saved"])
def test_a_setting_or_an_average_is_not_a_crowd(label):
    figure, _, _ = build_figure(
        _output(drawing="crowd", metric_id="m1", steps=[]), CLAIMS, [_metric(1, label, "2,000")]
    )
    assert figure is None


def test_only_counts_of_the_same_thing_are_compared():
    def drawn(*labels: str) -> str:
        metrics = [_metric(n, label, f"{n}00") for n, label in enumerate(labels, start=1)]
        ids = [m.id for m in metrics]
        asked = _output(drawing="compare", compare_ids=ids, metric_id="m1")
        return build_figure(asked, CLAIMS, metrics)[0]["kind"]

    assert drawn("Number of wards in Lima", "Number of wards in Quito") == "compare"
    assert drawn("median rent in Lima", "median rent in Quito") == "compare"
    assert drawn("Number of wards", "Number of residents") != "compare"
    assert drawn("Minimum residents per ward", "residents of the ward") != "compare"


def test_labels_do_not_repeat_what_the_number_says():
    recipes = [_metric(1, "Number of recipes in the dataset", "30,000")]
    figure, _, _ = build_figure(_output(drawing="crowd", metric_id="m1"), CLAIMS, recipes)
    assert figure["label"] == "recipes in the dataset"
    spanish = [_metric(1, "personas en paro por municipio del sur", "30,000")]
    figure, _, _ = build_figure(_output(drawing="crowd", metric_id="m1"), CLAIMS, spanish)
    assert figure["kind"] == "steps"


def test_each_drawing_comes_from_verified_facts():
    crowd, shown, _ = build_figure(_output(drawing="crowd", metric_id="m1"), CLAIMS, LISTINGS)
    assert crowd == {
        "kind": "crowd", "label": "Barcelona listings", "shown": "11,737", "value": 11737
    }
    assert shown == ["m1"]
    # A percentage is a share whatever the model called it.
    share, _, _ = build_figure(_output(drawing="crowd", metric_id="m3"), CLAIMS, LISTINGS)
    assert share["kind"] == "share" and share["value"] == 55
    compare, shown, _ = build_figure(
        _output(drawing="compare", compare_ids=["m1", "m2"]), CLAIMS, LISTINGS
    )
    assert compare["kind"] == "compare" and shown == ["m1", "m2"]
    steps, _, _ = build_figure(_output(), CLAIMS, LISTINGS)
    assert steps == {"kind": "steps", "steps": [s["label"] for s in STEPS]}


def test_a_drawing_that_does_not_hold_is_replaced():
    # Listings against a percentage: not the same thing, so the steps are drawn instead.
    figure, _, _ = build_figure(
        _output(drawing="compare", compare_ids=["m1", "m3"]), CLAIMS, LISTINGS
    )
    assert figure["kind"] == "steps"
    # Steps nobody wrote in the README are dropped, and the first drawable metric is used.
    invented = [{"label": f"train transformer {n}", "cites": ["c1"]} for n in "abc"]
    figure, shown, steps = build_figure(_output(steps=invented), CLAIMS, LISTINGS)
    assert (figure["kind"], shown, steps) == ("crowd", ["m1"], [])
    # A made-up metric id draws nothing by itself.
    figure, _, _ = build_figure(
        _output(drawing="crowd", metric_id="m9", steps=[]), CLAIMS, []
    )
    assert figure is None


def test_the_drawing_tells_the_same_story_as_the_headline():
    asked = _output(drawing="crowd", metric_id="m2")
    figure, shown, _ = build_figure(asked, CLAIMS, LISTINGS, "m3")
    assert (figure["kind"], shown) == ("share", ["m3"])
    # 47 dots are not a crowd: the steps say more.
    few = [_metric(1, "wards studied", "47")]
    asked = _output(drawing="crowd", metric_id="m1")
    assert build_figure(asked, CLAIMS, few)[0]["kind"] == "steps"
    assert build_figure(_output(steps=[], metric_id="m1"), CLAIMS, few)[0]["value"] == 47


def test_a_long_summary_is_shortened_not_dropped():
    from portfolio_curator.nodes.shorten import Shorter
    from portfolio_curator.nodes.shorten import shorten as cut

    def shorten(*answers: str) -> str:
        models = _Models(*(Shorter(text=answer) for answer in answers))
        runtime = Runtime(
            config=load_config(), github=None, models=models, telemetry=Telemetry(),
            started_at=datetime(2026, 12, 21, tzinfo=UTC), schema_version=3,
        )
        return cut("Maps 12 cities " + "x" * 120, 120, "any", runtime)

    assert shorten("Maps 12 cities.") == "Maps 12 cities."
    assert shorten("Maps 13 cities.", "Maps cities.") == "Maps cities."  # no new numbers
    assert shorten("y" * 121, "y" * 121).startswith("Maps 12 cities x")  # the check will reject it


def test_texts_are_checked():
    quotes = {"c1": "Scrapes 12 sites"}

    def problems(text: str, cites: tuple[str, ...] = ("c1",)) -> str:
        item = _output(teaser={"text": text, "cites": list(cites)}).teaser
        return " ".join(text_problems("teaser", item, quotes))

    assert problems("I scraped 12 sites.") == ""
    assert "not in any fact" in problems("I scraped 13 sites.")
    assert "cap 70" in problems("x" * 71)
    assert "advert" in problems("Unlock seamless scraping.")
    assert "English" in problems("¿Quién tiene más paro?")
    assert "English" in problems("Una app para buscar datos.")
    assert "cite only" in problems("I scraped 12 sites.", ("c7",))
    assert "another project" in problems("Does matcha follow the expats? I checked in eight cities")
    assert "this project" in problems("This project scrapes 12 sites.")


def test_new_projects_wear_colours_nobody_wears():
    assert set(PALETTE_MOODS) == set(PALETTE_NAMES)
    assert "lemon" not in free_palettes([{"palette": "lemon"}])
    assert free_palettes([{"palette": name} for name in PALETTE_NAMES]) == list(PALETTE_NAMES)


class _Models:
    """Answers in order, and keeps the prompts it was given."""

    def __init__(self, *answers: DesignerOutput | Exception) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def structured(self, *, user: str, **_: object) -> DesignerOutput:
        self.prompts.append(user)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _design(models: _Models, looks: list[dict] | None = None):
    runtime = Runtime(
        config=load_config(), github=None, models=models, telemetry=Telemetry(),
        started_at=datetime(2026, 12, 21, tzinfo=UTC), schema_version=3,
    )
    entry = {"title": "X", "summary": "A map."}
    return try_design(REPO, entry, CLAIMS, LISTINGS, looks or [], runtime)


def test_design_sends_problems_back_and_returns_a_valid_look():
    bad = _output(teaser={"text": "Unlock 99 insights.", "cites": ["c1"]})
    models = _Models(bad, _output())
    look, fields, _ = _design(models, [{"palette": "lemon", "teaser": "Taken."}])
    assert "sounds like an advert" in models.prompts[1] and "99" in models.prompts[1]
    assert look["palette"] != "lemon"  # worn already
    Look.model_validate(look)
    assert {"look.teaser", "look.hook", "look.step.1"} <= set(fields)


def test_design_asks_again_for_a_drawing_and_keeps_good_texts():
    undrawn = _output(steps=[])
    bad_texts = _output(teaser={"text": "", "cites": []})
    models = _Models(undrawn, bad_texts, bad_texts)
    runtime = Runtime(
        config=load_config(), github=None, models=models, telemetry=Telemetry(),
        started_at=datetime(2026, 12, 21, tzinfo=UTC), schema_version=3,
    )
    claims = [*CLAIMS, _claim(4, "11,737 Barcelona listings")]
    undrawn.hook.cites = ["c4"]
    look, _, _ = try_design(REPO, {"title": "X", "summary": "x"}, claims, [], [], runtime)
    assert "steps: give 3" in models.prompts[1]
    assert look["teaser"] == undrawn.teaser.text and "figure" not in look


def test_a_why_question_is_asked_again_but_never_costs_the_design():
    why = {"text": "Why is it so dear?", "cites": ["c1"]}
    hook = {"text": "I scraped the listings.", "cites": ["c1"]}
    first, second = _output(teaser=why, hook=hook), _output(teaser=why, hook=hook, steps=[])
    models = _Models(first, second, first)
    runtime = Runtime(
        config=load_config(), github=None, models=models, telemetry=Telemetry(),
        started_at=datetime(2026, 12, 21, tzinfo=UTC), schema_version=3,
    )
    look, _, _ = try_design(REPO, {"title": "X", "summary": "x"}, CLAIMS, [], [], runtime)
    assert "don't say why" in models.prompts[1]
    assert look["teaser"] == why["text"] and look["figure"]["kind"] == "steps"


def test_a_long_text_keeps_its_whole_sentences():
    assert _whole_sentences("One here. Two here. Three here.", 20) == "One here. Two here."
    assert _whole_sentences("No sentence ends in this", 10) == "No sentence ends in this"


def test_a_failed_design_does_not_lose_the_project():
    bad = _output(teaser={"text": "", "cites": []})
    assert _design(_Models(bad, bad, bad)) is None
    assert _design(_Models(LLMOutputError("invalid JSON"))) is None


def _meta(name: str, homepage: str | None = None) -> dict:
    return {
        "name": name,
        "url": f"https://github.com/renzorico/{name}",
        "homepageUrl": homepage,
    }


def test_hand_written_entries_without_a_code_link_are_recognised():
    entries = [
        {"slug": "spotify-story", "links": {"live": "https://renzorico.github.io/spotify-story/"}},
        {"slug": "how-far", "links": {"live": "https://howfaristoofar.vercel.app"}},
    ]
    assert rules.find_entry(_meta("spotify-story"), entries) is entries[0]
    renamed = _meta("how-far-is-too-far", "https://www.howfaristoofar.vercel.app/")
    assert rules.find_entry(renamed, entries) is entries[1]
    assert rules.find_entry(_meta("new-thing"), entries) is None


def test_private_repos_never_get_a_code_link():
    live = REPO.model_copy(update={"private": True, "homepage": "https://example.com"})
    assert rules.links_for(live) == {"live": "https://example.com"}
    assert rules.action_for(live, "featured") == "create"
    hidden = live.model_copy(update={"homepage": None})
    assert rules.action_for(hidden, "featured") == "none"
    assert rules.links_for(REPO) == {"repo": REPO.url}
