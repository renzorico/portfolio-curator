from datetime import UTC, datetime

import pytest

from portfolio_curator import rules
from portfolio_curator.config import load_config
from portfolio_curator.evals import tier_metrics
from portfolio_curator.llm import Telemetry
from portfolio_curator.models import (
    Claim,
    Decision,
    Draft,
    FieldDraft,
    MetricClaim,
    Rejection,
    RepoFacts,
    RepoSnapshot,
)
from portfolio_curator.nodes.fact_checker import check_draft
from portfolio_curator.runlog import build_run_log

CONFIG = load_config()


def _meta(name, **extra):
    return {
        "name": name,
        "isFork": False,
        "isArchived": False,
        "isPrivate": False,
        **extra,
    }


@pytest.mark.parametrize(
    ("meta", "excluded"),
    [
        (_meta("data-sql-queries"), True),
        (_meta("dotfiles"), True),
        (_meta("legalize-co", isFork=True), True),
        (_meta("terminal-portfolio"), True),
        (_meta("wimbledon-predictor"), False),
        (_meta("my-data-project"), False),
    ],
)
def test_exclusions(meta, excluded):
    assert (rules.exclusion_reason(meta, CONFIG) is not None) == excluded


def test_private_repos_not_publishable_unless_allowlisted():
    assert not rules.is_publishable(_meta("secret", isPrivate=True), CONFIG)
    allowlisted = CONFIG.model_copy(
        update={
            "filters": CONFIG.filters.model_copy(
                update={"private_allowlist": ["secret"]}
            )
        }
    )
    assert rules.is_publishable(_meta("secret", isPrivate=True), allowlisted)


def _repo(**extra):
    base = dict(
        full_name="renzorico/x",
        name="x",
        url="https://github.com/renzorico/x",
        private=False,
        publishable=True,
        fork=False,
        archived=False,
        pushed_at="2026-11-30T10:00:00Z",
    )
    return RepoSnapshot(**{**base, **extra})


def test_manual_entries_are_never_overwritten():
    manual = _repo(existing_entry={"source": "manual"})
    agent = _repo(existing_entry={"source": "agent"})
    assert rules.action_for(manual, "featured") == "keep"
    assert rules.action_for(agent, "standard") == "update"
    assert rules.action_for(_repo(), "standard") == "create"
    assert rules.action_for(_repo(), "skip") == "none"
    assert rules.action_for(_repo(publishable=False), "featured") == "none"


def test_tiers_and_recency():
    now = datetime(2026, 12, 1, tzinfo=UTC)
    assert rules.recency_score("2026-11-30T00:00:00Z", now) == 2
    assert rules.recency_score("2026-07-01T00:00:00Z", now) == 1
    assert rules.recency_score("2024-01-01T00:00:00Z", now) == 0
    assert [rules.tier_for(t, CONFIG) for t in (10, 6, 4, 3)] == [
        "featured",
        "standard",
        "archive",
        "skip",
    ]


FACTS = RepoFacts(
    repo="renzorico/x",
    title="X",
    one_liner="x",
    category="ml",
    stack=["python"],
    claims=[
        Claim(
            id="c1",
            field="data",
            text="74,848 matches",
            quote="74,848 ATP matches",
            line=1,
        ),
        Claim(id="c2", field="result", text="invented", quote="nope", line=2),
    ],
    metrics=[
        MetricClaim(
            id="m1", label="matches", value="74,848", quote="74,848 ATP", line=1
        )
    ],
)


def _draft(**fields):
    base = {
        name: FieldDraft(text="A model.", cites=["c1"])
        for name in ("summary", "problem", "data", "approach", "challenge", "result")
    }
    base["title"] = FieldDraft(text="X", cites=[])
    base.update(fields)
    return Draft(
        repo="renzorico/x", revision=0, entry={}, fields=base, metric_ids=["m1"]
    )


def test_draft_passes_when_numbers_come_from_cited_quotes():
    rejections, _ = check_draft(
        _repo(),
        FACTS,
        _draft(data=FieldDraft(text="Trained on 74,848 matches.", cites=["c1"])),
        ["c1"],
        ["m1"],
    )
    assert rejections == []


def test_draft_rejects_invented_numbers_and_rejected_citations():
    rejections, feedback = check_draft(
        _repo(),
        FACTS,
        _draft(
            result=FieldDraft(text="Reached 99% accuracy.", cites=["c1"]),
            approach=FieldDraft(text="Did a thing.", cites=["c2"]),
            problem=FieldDraft(text="No citation.", cites=[]),
        ),
        ["c1"],
        ["m1"],
    )
    reasons = {r.item: r.reason for r in rejections}
    assert reasons["result"] == "unsupported number"
    assert reasons["approach"].startswith("cites rejected facts")
    assert reasons["problem"] == "cites no fact"
    assert len(feedback) == 3



def test_draft_rejects_fields_over_the_site_caps():
    rejections, feedback = check_draft(
        _repo(),
        FACTS,
        _draft(
            summary=FieldDraft(text="A model " * 16, cites=["c1"]),  # 127 chars
            approach=FieldDraft(text="x" * 180, cites=["c1"]),  # at the cap
        ),
        ["c1"],
        ["m1"],
    )
    assert [(r.item, r.reason) for r in rejections] == [("summary", "too long")]
    assert feedback == [
        "summary: 127 characters, cap 120; cut at least 17 characters "
        "(drop a clause, not just a word)"
    ]

def test_tier_metrics():
    pairs = [
        ("featured", "featured"),
        ("standard", "featured"),
        ("skip", "skip"),
        ("archive", "skip"),
    ]
    metrics = tier_metrics(pairs)
    assert metrics["accuracy"] == 0.5
    assert metrics["perTier"]["featured"]["precision"] == 0.5
    assert metrics["perTier"]["featured"]["recall"] == 1.0
    assert metrics["perTier"]["skip"]["recall"] == 1.0
    assert metrics["withinOneTier"] == 1.0
    assert (
        metrics["confusion"]["matrix"][1][0] == 1
    )  # expected standard, predicted featured


def test_run_log_hides_private_repo_names():
    private = _repo(
        full_name="renzorico/secret", name="secret", private=True, publishable=False
    )
    decision = Decision(
        repo="renzorico/secret",
        tier="standard",
        action="none",
        total=6,
        scores={},
        reason="total 6/10",
    )
    rejection = Rejection(
        repo="renzorico/secret",
        stage="analyst",
        item="c1",
        text="(private)",
        reason="quote not in README",
    )
    now = datetime(2026, 12, 1, tzinfo=UTC)
    log = build_run_log(
        repos=[private],
        decisions={"renzorico/secret": decision},
        rejections=[rejection],
        written={},
        telemetry=Telemetry(),
        started_at=now,
        finished_at=now,
        window_start=now,
        build=None,
        errors=0,
    )
    assert "secret" not in log.model_dump_json()



@pytest.mark.parametrize(
    ("homepage", "score"),
    [
        ("https://renzorico.github.io/31-nits/", 2),
        ("http://example.org", 2),
        ("", 0),
        (None, 0),
        ("javascript:alert(1)", 0),
    ],
)
def test_homepage_sets_shipped_floor(homepage, score):
    assert rules.homepage_shipped_score(_repo(homepage=homepage)) == score


@pytest.mark.parametrize(
    ("label", "value", "dropped"),
    [
        ("unit tests", "42", True),
        ("tests passing", "120", True),
        ("golden cases", "30", True),
        ("validation checks", "15", True),
        ("Tests", "88", True),
        ("A/B test uplift", "+4%", False),
        ("t-test p-value", "0.03", False),
        ("listings analysed", "12,000", False),
    ],
)
def test_test_count_metrics_are_dropped(label, value, dropped):
    assert rules.is_test_count_metric(label, value) is dropped


def _story_draft(**fields):
    base = {
        "title": FieldDraft(text="X", cites=[]),
        "summary": FieldDraft(text="A model.", cites=["c1"]),
        "story.1.heading": FieldDraft(text="Where 74,848 matches lead", cites=[]),
        "story.1.text": FieldDraft(text="Trained on 74,848 matches.", cites=["c1"]),
        "story.2.heading": FieldDraft(text="Clay courts skew it", cites=[]),
        "story.2.text": FieldDraft(text="A model.", cites=["c1"]),
    }
    base.update(fields)
    return Draft(
        repo="renzorico/x", revision=0, entry={}, fields=base, metric_ids=["m1"]
    )


def test_story_draft_passes_with_specific_headings_and_cited_numbers():
    rejections, _ = check_draft(_repo(), FACTS, _story_draft(), ["c1"], ["m1"])
    assert rejections == []


def test_story_draft_rejects_generic_headings_long_text_and_invented_numbers():
    rejections, feedback = check_draft(
        _repo(),
        FACTS,
        _story_draft(
            **{
                "story.1.heading": FieldDraft(text="Results:", cites=[]),
                "story.2.heading": FieldDraft(text="The 99 lines that matter", cites=[]),
                "story.2.text": FieldDraft(text="x" * 221, cites=["c1"]),
            }
        ),
        ["c1"],
        ["m1"],
    )
    reasons = {r.item: r.reason for r in rejections}
    assert reasons == {
        "story.1.heading": "generic heading",
        "story.2.heading": "unsupported number",
        "story.2.text": "too long",
    }
    assert len(feedback) == 3


def test_v2_entry_has_story_headline_and_pen_only():
    from portfolio_curator.nodes.writer import WriterOutputV2, build_entry
    from portfolio_curator.runtime import Runtime

    runtime = Runtime(
        config=CONFIG,
        github=None,
        models=None,
        telemetry=Telemetry(),
        started_at=datetime(2026, 12, 7, tzinfo=UTC),
        schema_version=2,
    )
    output = WriterOutputV2.model_validate(
        {
            "title": "X",
            "summary": {"text": "A model.", "cites": ["c1"]},
            "story": [
                {"heading": "Where it starts", "text": "One.", "cites": ["c1"]},
                {"heading": "What it can't show", "text": "Two.", "cites": ["c1"]},
            ],
            "headline_id": "m1",
            "metric_ids": ["m1"],
            "category": "ml",
            "stack": ["Python"],
            "pen": "teal",
        }
    )
    decision = Decision(
        repo="renzorico/x", tier="standard", action="create", total=6, scores={}, reason=""
    )
    entry = build_entry(
        _repo(readme="74,848 ATP matches\n"), decision, output, FACTS.metrics, runtime
    )
    assert [s["heading"] for s in entry["story"]] == ["Where it starts", "What it can't show"]
    assert entry["headline"]["value"] == "74,848"
    assert entry["headline"]["source"].endswith("#L1")
    assert entry["metrics"] == []  # the headline is not repeated in metrics
    assert entry["drawing"] == {"pen": "teal"}
    assert "problem" not in entry


def test_schema_failures_become_writer_feedback():
    from portfolio_curator.nodes.fact_checker import check_entry_schema

    draft = Draft(
        repo="renzorico/x",
        revision=0,
        entry={"slug": "x", "story": [{"heading": "h", "text": "t"}]},
        fields={},
        metric_ids=[],
    )
    rejections, feedback = check_entry_schema(_repo(), draft, 2)
    assert rejections and all(r.reason == "schema" for r in rejections)
    assert any(line.startswith("story:") for line in feedback)  # 1 section, needs 2


def test_story_draft_rejects_example_and_taken_headings():
    rejections, feedback = check_draft(
        _repo(),
        FACTS,
        _story_draft(
            **{
                "story.1.heading": FieldDraft(text="What It Cannot Show", cites=[]),
                "story.2.heading": FieldDraft(text="Clay courts skew it.", cites=[]),
            }
        ),
        ["c1"],
        ["m1"],
        frozenset({rules.heading_key("Clay courts skew it")}),
    )
    assert {r.item: r.reason for r in rejections} == {
        "story.1.heading": "reused heading",
        "story.2.heading": "reused heading",
    }
    assert all("own subject" in line for line in feedback)


def test_fact_checker_rejects_headings_taken_on_master_or_earlier_in_the_run():
    from portfolio_curator.models import FactCheck
    from portfolio_curator.nodes.fact_checker import fact_checker
    from portfolio_curator.runtime import RUNTIME_KEY, Runtime

    def story_entry(slug, first_heading):
        return {
            "slug": slug,
            "story": [
                {"heading": first_heading, "text": "One."},
                {"heading": f"{slug} detail", "text": "Two."},
            ],
        }

    def draft(name, slug, first_heading):
        fields = _story_draft(
            **{
                "story.1.heading": FieldDraft(text=first_heading, cites=[]),
                "story.2.heading": FieldDraft(text=f"{slug} detail", cites=[]),
            }
        ).fields
        return Draft(
            repo=name, revision=0, entry=story_entry(slug, first_heading),
            fields=fields, metric_ids=["m1"],
        )

    names = ["renzorico/a", "renzorico/b", "renzorico/c"]
    runtime = Runtime(
        config=CONFIG, github=None, models=None, telemetry=Telemetry(),
        started_at=datetime(2026, 12, 7, tzinfo=UTC), schema_version=2,
        existing_entries=[story_entry("other", "Clay courts skew it")],
    )
    verified = FactCheck(
        repo="x", verified_claim_ids=["c1"], verified_metric_ids=["m1"],
        rejections=[], draft_ok=False, feedback=[],
    )
    state = {
        "repos": [_repo(full_name=n, name=n.split("/")[1]) for n in names],
        "facts": dict.fromkeys(names, FACTS),
        "checks": {n: verified.model_copy(update={"repo": n}) for n in names},
        "drafts": {
            "renzorico/a": draft("renzorico/a", "a", "Clay courts skew it"),
            "renzorico/b": draft("renzorico/b", "b", "Ranking points lie"),
            "renzorico/c": draft("renzorico/c", "c", "Ranking points lie"),
        },
    }
    checks = fact_checker(state, {"configurable": {RUNTIME_KEY: runtime}})["checks"]
    reused = {
        n: [r.item for r in c.rejections if r.reason == "reused heading"]
        for n, c in checks.items()
    }
    assert reused == {
        "renzorico/a": ["story.1.heading"],  # taken on master
        "renzorico/b": [],  # first to use it in this run
        "renzorico/c": ["story.1.heading"],  # taken by b
    }


def test_reserved_slugs_get_a_suffix():
    assert rules.slug_for("notes") == "notes-project"
    assert rules.slug_for("31-nits") == "31-nits"


def test_v2_writer_skips_metrics_over_the_site_caps():
    from portfolio_curator.nodes.writer import _showable

    metrics = [
        MetricClaim(id="m1", label="matches", value="74,848", quote="q", line=1),
        MetricClaim(
            id="m2", label="range", value="from 1864 to the present day", quote="q", line=1
        ),
        MetricClaim(id="m3", label="unit tests", value="42", quote="q", line=1),
    ]
    assert [m.id for m in _showable(metrics, 2)] == ["m1"]
    assert [m.id for m in _showable(metrics, 1)] == ["m1", "m2"]


def test_metric_source_fits_the_cap_for_long_repo_names():
    from portfolio_curator.nodes.writer import _metric_source

    name = "a-very-long-repository-name-for-a-data-project-about-housing-in-spain-2026"
    repo = _repo(
        full_name=f"renzorico/{name}",
        name=name,
        url=f"https://github.com/renzorico/{name}",
        head_sha="f77064c3a170eab90f7ddc3b2c9b0737ede80619",
    )
    link = _metric_source(repo, 123)
    assert len(link) <= 160 and "/blob/f77064c3a170/README.md#L123" in link
    short_name = _metric_source(_repo(head_sha="f" * 40), 1)
    assert f"/blob/{'f' * 40}/" in short_name  # full commit id when it fits


def test_facts_are_checked_before_anyone_writes():
    from portfolio_curator.nodes.fact_checker import SupportOutput, verify_facts
    from portfolio_curator.runtime import RUNTIME_KEY, Runtime

    class Supports:
        def structured(self, **_):
            return SupportOutput(verdicts=[{"id": "c1", "supported": False}])

    runtime = Runtime(
        config=CONFIG, github=None, models=Supports(), telemetry=Telemetry(),
        started_at=datetime(2026, 12, 21, tzinfo=UTC), schema_version=3,
    )
    quotes = [fact.quote for fact in [*FACTS.claims, *FACTS.metrics]]
    repo = _repo(readme="\n".join(quotes))
    state = {"repos": [repo], "facts": {repo.full_name: FACTS}}
    check = verify_facts(state, {"configurable": {RUNTIME_KEY: runtime}})["checks"][repo.full_name]
    assert "c1" not in check.verified_claim_ids
    assert not check.draft_ok
